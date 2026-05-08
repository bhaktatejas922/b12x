// PCIe-only custom allreduce extension.
// System-scope barriers for cross-GPU visibility over PCIe switch fabric.

#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

#define CHECK_CUDA_SUCCESS(cmd)                                         \
  do {                                                                  \
    cudaError_t e = cmd;                                                \
    if (e != cudaSuccess) {                                             \
      std::stringstream _message;                                       \
      auto s = cudaGetErrorString(e);                                   \
      _message << std::string(s) + "\n" << __FILE__ << ':' << __LINE__; \
      throw std::runtime_error(_message.str());                         \
    }                                                                   \
  } while (0)

namespace pcie_allreduce {

constexpr int kMaxBlocks = 36;
using FlagType = uint32_t;

// 128B stride per rank to avoid PCIe false sharing.
constexpr int kFlagStride = 32;

struct Signal {
  alignas(128) FlagType self_counter[kMaxBlocks][8];
  alignas(128) FlagType peer_counter[2][kMaxBlocks][16 * kFlagStride];
  alignas(128) FlagType grid_count;
  alignas(128) FlagType grid_epoch;
  alignas(128) FlagType grid_counter;
  alignas(128) FlagType grid_peer_counter[2][16 * kFlagStride];
};

struct __align__(16) RankData {
  const void* __restrict__ ptrs[8];
};

struct __align__(16) RankSignals {
  Signal* signals[8];
};

template <typename T, int sz>
struct __align__(alignof(T) * sz) array_t {
  T data[sz];
  using type = T;
  static constexpr int size = sz;
};

template <typename T>
struct packed_t {
  using P = array_t<T, 16 / sizeof(T)>;
  using A = array_t<float, 16 / sizeof(T)>;
};

#define DINLINE __device__ __forceinline__

DINLINE float upcast_s(float val) { return val; }
DINLINE float upcast_s(half val) { return __half2float(val); }

template <typename T>
DINLINE T downcast_s(float val);
template <>
DINLINE half downcast_s(float val) {
  return __float2half(val);
}

DINLINE half& assign_add(half& a, half b) {
  a = __hadd(a, b);
  return a;
}
DINLINE float& assign_add(float& a, float b) {
  return a += b;
}

#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
DINLINE float upcast_s(nv_bfloat16 val) { return __bfloat162float(val); }
template <>
DINLINE nv_bfloat16 downcast_s(float val) {
  return __float2bfloat16(val);
}
DINLINE nv_bfloat16& assign_add(nv_bfloat16& a, nv_bfloat16 b) {
  a = __hadd(a, b);
  return a;
}
#endif

template <typename T, int N>
DINLINE array_t<T, N>& packed_assign_add(array_t<T, N>& a, array_t<T, N> b) {
#pragma unroll
  for (int i = 0; i < N; i++) assign_add(a.data[i], b.data[i]);
  return a;
}

template <typename T, int N>
DINLINE array_t<float, N> upcast(array_t<T, N> val) {
  if constexpr (std::is_same<T, float>::value) {
    return val;
  } else {
    array_t<float, N> out;
#pragma unroll
    for (int i = 0; i < N; i++) out.data[i] = upcast_s(val.data[i]);
    return out;
  }
}

template <typename O>
DINLINE O downcast(array_t<float, O::size> val) {
  if constexpr (std::is_same<typename O::type, float>::value) {
    return val;
  } else {
    O out;
#pragma unroll
    for (int i = 0; i < O::size; i++) out.data[i] = downcast_s<typename O::type>(val.data[i]);
    return out;
  }
}

static DINLINE void st_flag_relaxed(FlagType* flag_addr, FlagType flag) {
  asm volatile("st.relaxed.sys.global.u32 [%1], %0;" ::"r"(flag), "l"(flag_addr));
}

static DINLINE FlagType ld_flag_relaxed(FlagType* flag_addr) {
  FlagType flag;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(flag) : "l"(flag_addr));
  return flag;
}

template <int ngpus, bool is_start>
DINLINE void multi_gpu_barrier(const RankSignals& sg, Signal* self_sg, int rank) {
  if constexpr (!is_start) {
    __threadfence_system();
    __syncthreads();
  }
  if (threadIdx.x < ngpus) {
    __threadfence_system();
    auto val = self_sg->self_counter[blockIdx.x][threadIdx.x] += 1;
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->peer_counter[val % 2][blockIdx.x][rank * kFlagStride];
    auto self_counter_ptr = &self_sg->peer_counter[val % 2][blockIdx.x][threadIdx.x * kFlagStride];
    st_flag_relaxed(peer_counter_ptr, val);
    while (ld_flag_relaxed(self_counter_ptr) != val)
      ;
  }
  __syncthreads();
}

template <int ngpus, bool is_start>
DINLINE void multi_gpu_grid_barrier(const RankSignals& sg, Signal* self_sg, int rank) {
  if constexpr (!is_start) {
    __threadfence_system();
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    auto old_epoch = ld_flag_relaxed(&self_sg->grid_epoch);
    auto arrived = atomicAdd(&self_sg->grid_count, static_cast<FlagType>(1));
    if (arrived == static_cast<FlagType>(gridDim.x - 1)) {
      __threadfence_system();
      auto val = self_sg->grid_counter += 1;
#pragma unroll
      for (int peer = 0; peer < ngpus; peer++) {
        auto peer_counter_ptr = &sg.signals[peer]->grid_peer_counter[val % 2][rank * kFlagStride];
        st_flag_relaxed(peer_counter_ptr, val);
      }
#pragma unroll
      for (int peer = 0; peer < ngpus; peer++) {
        auto self_counter_ptr = &self_sg->grid_peer_counter[val % 2][peer * kFlagStride];
        while (ld_flag_relaxed(self_counter_ptr) != val)
          ;
      }
      st_flag_relaxed(&self_sg->grid_count, static_cast<FlagType>(0));
      __threadfence_system();
      st_flag_relaxed(&self_sg->grid_epoch, old_epoch + 1);
    } else {
      while (ld_flag_relaxed(&self_sg->grid_epoch) == old_epoch)
        ;
    }
  }
  __syncthreads();
}

template <typename P, int ngpus, typename A>
DINLINE P packed_reduce(const P* ptrs[], int idx) {
  A tmp = upcast(ptrs[0][idx]);
#pragma unroll
  for (int i = 1; i < ngpus; i++) packed_assign_add(tmp, upcast(ptrs[i][idx]));
  return downcast<P>(tmp);
}

template <typename P, int ngpus>
DINLINE P packed_reduce_native(const P* ptrs[], int idx) {
  P tmp = ptrs[0][idx];
#pragma unroll
  for (int i = 1; i < ngpus; i++) packed_assign_add(tmp, ptrs[i][idx]);
  return tmp;
}

// 1-stage allreduce with staggered peer reads and start-barrier-only.
// The end barrier is avoided by alternating between two eager IPC buffers.
template <typename T, int ngpus, bool use_grid_barrier = false, bool native_bf16_reduce = false>
__global__ void __launch_bounds__(512, 1) pcie_allreduce_kernel(
    RankData* _dp, RankSignals sg, Signal* self_sg, T* __restrict__ result, int rank, int size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  auto dp = *_dp;
  const P* rotated[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; i++) {
    rotated[i] = (const P*)dp.ptrs[(rank + i) % ngpus];
  }
  if constexpr (use_grid_barrier) {
    multi_gpu_grid_barrier<ngpus, true>(sg, self_sg, rank);
  } else {
    multi_gpu_barrier<ngpus, true>(sg, self_sg, rank);
  }
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size; idx += gridDim.x * blockDim.x) {
    if constexpr (native_bf16_reduce && std::is_same<T, nv_bfloat16>::value) {
      ((P*)result)[idx] = packed_reduce_native<P, ngpus>(rotated, idx);
    } else {
      ((P*)result)[idx] = packed_reduce<P, ngpus, A>(rotated, idx);
    }
  }
}

// 2-stage allreduce for large PCIe payloads:
//   1. each rank reduces only its output shard
//   2. ranks gather reduced shards from peer output buffers
//
// Work ownership is kept stable across both phases: the CTA/thread that copies
// an element in phase 2 has the same block id as the CTA that produced that
// element on the owner rank in phase 1. The per-block cross-GPU barrier is
// therefore sufficient and avoids a global inter-CTA barrier requirement.
template <typename T, int ngpus, bool use_grid_barrier = false, bool native_bf16_reduce = false>
__global__ void __launch_bounds__(512, 1) pcie_rsag_allreduce_kernel(
    RankData* _in_dp,
    RankData* _out_dp,
    RankSignals sg,
    Signal* self_sg,
    T* __restrict__ result,
    T* __restrict__ final_result,
    int rank,
    int size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  auto in_dp = *_in_dp;
  auto out_dp = *_out_dp;
  const P* in_ptrs[ngpus];
  const P* out_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; i++) {
    in_ptrs[i] = (const P*)in_dp.ptrs[i];
    out_ptrs[i] = (const P*)out_dp.ptrs[i];
  }

  if constexpr (use_grid_barrier) {
    multi_gpu_grid_barrier<ngpus, true>(sg, self_sg, rank);
  } else {
    multi_gpu_barrier<ngpus, true>(sg, self_sg, rank);
  }

  const int chunk = (size + ngpus - 1) / ngpus;
  const int shard_begin = rank * chunk;
  const int shard_end = min(shard_begin + chunk, size);
  const int stride = gridDim.x * blockDim.x;
  P* reduce_result = reinterpret_cast<P*>(result);
  P* gather_result = reinterpret_cast<P*>(final_result);

  for (int idx = shard_begin + blockIdx.x * blockDim.x + threadIdx.x; idx < shard_end; idx += stride) {
    if constexpr (native_bf16_reduce && std::is_same<T, nv_bfloat16>::value) {
      reduce_result[idx] = packed_reduce_native<P, ngpus>(in_ptrs, idx);
    } else {
      reduce_result[idx] = packed_reduce<P, ngpus, A>(in_ptrs, idx);
    }
  }

  if constexpr (use_grid_barrier) {
    multi_gpu_grid_barrier<ngpus, false>(sg, self_sg, rank);
  } else {
    multi_gpu_barrier<ngpus, false>(sg, self_sg, rank);
  }

#pragma unroll
  for (int owner = 0; owner < ngpus; owner++) {
    if (owner == rank && reduce_result == gather_result) continue;
    const int begin = owner * chunk;
    const int end = min(begin + chunk, size);
    const P* src = owner == rank ? reduce_result : out_ptrs[owner];
    for (int idx = begin + blockIdx.x * blockDim.x + threadIdx.x; idx < end; idx += stride) {
      gather_result[idx] = src[idx];
    }
  }

  // The reduced output is a peer source for other ranks. Complete the
  // all-gather phase before any rank can reuse the same registered output
  // buffer in the next collective.
  if constexpr (use_grid_barrier) {
    multi_gpu_grid_barrier<ngpus, false>(sg, self_sg, rank);
  } else {
    multi_gpu_barrier<ngpus, false>(sg, self_sg, rank);
  }
}

using IPC_KEY = std::array<uint8_t, sizeof(cudaIpcMemHandle_t)>;

static std::vector<int64_t> handle_to_bytes(const std::string& handle) {
  std::vector<int64_t> bytes;
  bytes.reserve(handle.size());
  for (unsigned char byte : handle) bytes.push_back(static_cast<int64_t>(byte));
  return bytes;
}

class PCIeAllreduce {
 public:
  int rank_;
  int world_size_;

  RankSignals sg_;
  std::unordered_map<void*, RankData*> buffers_;
  Signal* self_sg_;

  RankData *d_rank_data_base_, *d_rank_data_end_;
  std::vector<void*> graph_unreg_buffers_;
  std::map<IPC_KEY, char*> ipc_handles_;

  bool dbuf_enabled_ = false;
  int dbuf_slot_ = 0;
  void* dbuf_raw_[2][8] = {};
  RankData* dbuf_rd_[2] = {};

  PCIeAllreduce(Signal** signals, void* rank_data, size_t rank_data_sz, int rank, int world_size)
      : rank_(rank),
        world_size_(world_size),
        self_sg_(signals[rank]),
        d_rank_data_base_(reinterpret_cast<RankData*>(rank_data)),
        d_rank_data_end_(d_rank_data_base_ + rank_data_sz / sizeof(RankData)) {
    for (int i = 0; i < world_size_; i++) sg_.signals[i] = signals[i];
  }

  char* open_ipc_handle(const void* ipc_handle) {
    auto [it, new_handle] = ipc_handles_.insert({*((IPC_KEY*)ipc_handle), nullptr});
    if (new_handle) {
      char* ipc_ptr;
      CHECK_CUDA_SUCCESS(cudaIpcOpenMemHandle(
          (void**)&ipc_ptr, *((const cudaIpcMemHandle_t*)ipc_handle), cudaIpcMemLazyEnablePeerAccess));
      it->second = ipc_ptr;
    }
    return it->second;
  }

  std::pair<std::string, std::vector<int64_t>> get_graph_buffer_ipc_meta() {
    auto num_buffers = graph_unreg_buffers_.size();
    auto handle_sz = sizeof(cudaIpcMemHandle_t);
    std::string handles(handle_sz * num_buffers, static_cast<char>(0));
    std::vector<int64_t> offsets(num_buffers);
    for (size_t i = 0; i < num_buffers; i++) {
      auto ptr = graph_unreg_buffers_[i];
      void* base_ptr;
      if (cuPointerGetAttribute(&base_ptr, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, (CUdeviceptr)ptr) != CUDA_SUCCESS)
        throw std::runtime_error("failed to get pointer attr");
      CHECK_CUDA_SUCCESS(cudaIpcGetMemHandle((cudaIpcMemHandle_t*)&handles[i * handle_sz], base_ptr));
      offsets[i] = ((char*)ptr) - ((char*)base_ptr);
    }
    return std::make_pair(handles, offsets);
  }

  void check_rank_data_capacity(size_t num = 1) {
    if (d_rank_data_base_ + num > d_rank_data_end_)
      throw std::runtime_error("Rank data buffer overflow");
  }

  void register_pcie_buffers(void** ptrs0, void** ptrs1) {
    check_rank_data_capacity(2);
    for (int s = 0; s < 2; s++) {
      void** ptrs = s == 0 ? ptrs0 : ptrs1;
      RankData data;
      for (int i = 0; i < world_size_; i++) {
        data.ptrs[i] = ptrs[i];
        dbuf_raw_[s][i] = ptrs[i];
      }
      dbuf_rd_[s] = d_rank_data_base_++;
      CHECK_CUDA_SUCCESS(cudaMemcpy(dbuf_rd_[s], &data, sizeof(RankData), cudaMemcpyHostToDevice));
    }
    buffers_[ptrs0[rank_]] = dbuf_rd_[0];
    buffers_[ptrs1[rank_]] = dbuf_rd_[1];
    dbuf_enabled_ = true;
    dbuf_slot_ = 0;
  }

  void register_buffer(void** ptrs) {
    check_rank_data_capacity();
    RankData data;
    for (int i = 0; i < world_size_; i++) data.ptrs[i] = ptrs[i];
    auto d_data = d_rank_data_base_++;
    CHECK_CUDA_SUCCESS(cudaMemcpy(d_data, &data, sizeof(RankData), cudaMemcpyHostToDevice));
    buffers_[ptrs[rank_]] = d_data;
  }

  void register_graph_buffers(
      const std::vector<std::string>& handles, const std::vector<std::vector<int64_t>>& offsets) {
    auto num_buffers = graph_unreg_buffers_.size();
    check_rank_data_capacity(num_buffers);
    std::vector<RankData> rank_data(num_buffers);
    for (size_t i = 0; i < num_buffers; i++) {
      auto self_ptr = graph_unreg_buffers_[i];
      auto& rd = rank_data[i];
      for (int j = 0; j < world_size_; j++) {
        if (j != rank_) {
          char* handle = open_ipc_handle(&handles[j][i * sizeof(cudaIpcMemHandle_t)]);
          handle += offsets[j][i];
          rd.ptrs[j] = handle;
        } else {
          rd.ptrs[j] = self_ptr;
        }
      }
    }
    CHECK_CUDA_SUCCESS(
        cudaMemcpy(d_rank_data_base_, rank_data.data(), sizeof(RankData) * num_buffers, cudaMemcpyHostToDevice));
    d_rank_data_base_ += num_buffers;
    graph_unreg_buffers_.clear();
  }

  template <typename T>
  void allreduce(
      cudaStream_t stream,
      T* input,
      T* output,
      int size,
      bool force_registered = false,
      int threads = 512,
      int block_limit = 36,
      bool use_grid_barrier = false,
      bool native_bf16_reduce = false) {
    auto d = packed_t<T>::P::size;
    if (size % d != 0)
      throw std::runtime_error("allreduce requires input length to be multiple of " + std::to_string(d));
    if (block_limit > kMaxBlocks)
      throw std::runtime_error("max supported block limit is " + std::to_string(kMaxBlocks));
    if (threads <= 0 || threads > 512)
      throw std::runtime_error("threads must be in [1, 512]");

    RankData* ptrs;
    cudaStreamCaptureStatus status;
    CHECK_CUDA_SUCCESS(cudaStreamIsCapturing(stream, &status));

    if (dbuf_enabled_ && status != cudaStreamCaptureStatusActive && !force_registered) {
      int slot = dbuf_slot_ % 2;
      dbuf_slot_++;
      auto input_size = size * sizeof(T);
      AT_CUDA_CHECK(cudaMemcpyAsync(dbuf_raw_[slot][rank_], input, input_size, cudaMemcpyDeviceToDevice, stream));
      ptrs = dbuf_rd_[slot];
    } else if (status == cudaStreamCaptureStatusActive) {
      ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(input);
    } else {
      auto it = buffers_.find(input);
      if (it == buffers_.end())
        throw std::runtime_error(
            "buffer address " + std::to_string(reinterpret_cast<uint64_t>(input)) + " is not registered!");
      ptrs = it->second;
    }

    size /= d;
    int blocks = std::min(block_limit, (size + threads - 1) / threads);
    blocks = std::max(blocks, 1);

#define KL(ngpus)                                                                                  \
  do {                                                                                              \
    if (use_grid_barrier) {                                                                         \
      if (native_bf16_reduce) {                                                                     \
        pcie_allreduce_kernel<T, ngpus, true, true><<<blocks, threads, 0, stream>>>(                 \
            ptrs, sg_, self_sg_, output, rank_, size);                                              \
      } else {                                                                                      \
        pcie_allreduce_kernel<T, ngpus, true, false><<<blocks, threads, 0, stream>>>(                \
            ptrs, sg_, self_sg_, output, rank_, size);                                              \
      }                                                                                             \
    } else {                                                                                        \
      if (native_bf16_reduce) {                                                                     \
        pcie_allreduce_kernel<T, ngpus, false, true><<<blocks, threads, 0, stream>>>(                \
            ptrs, sg_, self_sg_, output, rank_, size);                                              \
      } else {                                                                                      \
        pcie_allreduce_kernel<T, ngpus, false, false><<<blocks, threads, 0, stream>>>(               \
            ptrs, sg_, self_sg_, output, rank_, size);                                              \
      }                                                                                             \
    }                                                                                               \
  } while (0)
    switch (world_size_) {
      case 2:
        KL(2);
        break;
      case 4:
        KL(4);
        break;
      case 6:
        KL(6);
        break;
      case 8:
        KL(8);
        break;
      default:
        throw std::runtime_error("only supports (2,4,6,8) gpus, got " + std::to_string(world_size_));
    }
#undef KL
  }

  template <typename T>
  void allreduce_rsag(
      cudaStream_t stream,
      T* input,
      T* output,
      int size,
      int threads = 512,
      int block_limit = 36,
      bool use_grid_barrier = false,
      bool native_bf16_reduce = false) {
    auto d = packed_t<T>::P::size;
    if (size % d != 0)
      throw std::runtime_error("allreduce_rsag requires input length to be multiple of " + std::to_string(d));
    if (block_limit > kMaxBlocks)
      throw std::runtime_error("max supported block limit is " + std::to_string(kMaxBlocks));
    if (threads <= 0 || threads > 512)
      throw std::runtime_error("threads must be in [1, 512]");
    cudaStreamCaptureStatus status;
    CHECK_CUDA_SUCCESS(cudaStreamIsCapturing(stream, &status));
    RankData* input_rank_data;
    RankData* output_rank_data;
    if (status == cudaStreamCaptureStatusActive) {
      input_rank_data = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(input);
      if (input == output) {
        output_rank_data = input_rank_data;
      } else {
        output_rank_data = d_rank_data_base_ + graph_unreg_buffers_.size();
        graph_unreg_buffers_.push_back(output);
      }
    } else {
      auto in_it = buffers_.find(input);
      if (in_it == buffers_.end())
        throw std::runtime_error(
            "input buffer address " + std::to_string(reinterpret_cast<uint64_t>(input)) + " is not registered!");
      auto out_it = buffers_.find(output);
      if (out_it == buffers_.end())
        throw std::runtime_error(
            "output buffer address " + std::to_string(reinterpret_cast<uint64_t>(output)) + " is not registered!");
      input_rank_data = in_it->second;
      output_rank_data = out_it->second;
    }

    size /= d;
    int blocks = std::min(block_limit, (size + threads - 1) / threads);
    blocks = std::max(blocks, 1);

#define KL(ngpus)                                                                                  \
  do {                                                                                              \
    if (use_grid_barrier) {                                                                         \
      if (native_bf16_reduce) {                                                                     \
        pcie_rsag_allreduce_kernel<T, ngpus, true, true><<<blocks, threads, 0, stream>>>(            \
            input_rank_data, output_rank_data, sg_, self_sg_, output, output, rank_, size);          \
      } else {                                                                                      \
        pcie_rsag_allreduce_kernel<T, ngpus, true, false><<<blocks, threads, 0, stream>>>(           \
            input_rank_data, output_rank_data, sg_, self_sg_, output, output, rank_, size);          \
      }                                                                                             \
    } else {                                                                                        \
      if (native_bf16_reduce) {                                                                     \
        pcie_rsag_allreduce_kernel<T, ngpus, false, true><<<blocks, threads, 0, stream>>>(           \
            input_rank_data, output_rank_data, sg_, self_sg_, output, output, rank_, size);          \
      } else {                                                                                      \
        pcie_rsag_allreduce_kernel<T, ngpus, false, false><<<blocks, threads, 0, stream>>>(          \
            input_rank_data, output_rank_data, sg_, self_sg_, output, output, rank_, size);          \
      }                                                                                             \
    }                                                                                               \
  } while (0)
    switch (world_size_) {
      case 2:
        KL(2);
        break;
      case 4:
        KL(4);
        break;
      case 6:
        KL(6);
        break;
      case 8:
        KL(8);
        break;
      default:
        throw std::runtime_error("only supports (2,4,6,8) gpus, got " + std::to_string(world_size_));
    }
#undef KL
  }

  template <typename T>
  void allreduce_rsag_buffered(
      cudaStream_t stream,
      T* input,
      T* output,
      int size,
      int threads = 512,
      int block_limit = 36,
      bool use_grid_barrier = false,
      bool native_bf16_reduce = false) {
    auto d = packed_t<T>::P::size;
    if (size % d != 0)
      throw std::runtime_error("allreduce_rsag_buffered requires input length to be multiple of " + std::to_string(d));
    if (block_limit > kMaxBlocks)
      throw std::runtime_error("max supported block limit is " + std::to_string(kMaxBlocks));
    if (threads <= 0 || threads > 512)
      throw std::runtime_error("threads must be in [1, 512]");
    if (!dbuf_enabled_)
      throw std::runtime_error("allreduce_rsag_buffered requires registered eager IPC buffers");

    cudaStreamCaptureStatus status;
    CHECK_CUDA_SUCCESS(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusActive)
      throw std::runtime_error("allreduce_rsag_buffered is not CUDA graph capturable");

    int slot = dbuf_slot_ % 2;
    dbuf_slot_++;
    auto input_size = size * sizeof(T);
    auto work = reinterpret_cast<T*>(dbuf_raw_[slot][rank_]);
    AT_CUDA_CHECK(cudaMemcpyAsync(work, input, input_size, cudaMemcpyDeviceToDevice, stream));

    size /= d;
    int blocks = std::min(block_limit, (size + threads - 1) / threads);
    blocks = std::max(blocks, 1);

#define KL(ngpus)                                                                                  \
  do {                                                                                              \
    if (use_grid_barrier) {                                                                         \
      if (native_bf16_reduce) {                                                                     \
        pcie_rsag_allreduce_kernel<T, ngpus, true, true><<<blocks, threads, 0, stream>>>(            \
            dbuf_rd_[slot], dbuf_rd_[slot], sg_, self_sg_, work, output, rank_, size);               \
      } else {                                                                                      \
        pcie_rsag_allreduce_kernel<T, ngpus, true, false><<<blocks, threads, 0, stream>>>(           \
            dbuf_rd_[slot], dbuf_rd_[slot], sg_, self_sg_, work, output, rank_, size);               \
      }                                                                                             \
    } else {                                                                                        \
      if (native_bf16_reduce) {                                                                     \
        pcie_rsag_allreduce_kernel<T, ngpus, false, true><<<blocks, threads, 0, stream>>>(           \
            dbuf_rd_[slot], dbuf_rd_[slot], sg_, self_sg_, work, output, rank_, size);               \
      } else {                                                                                      \
        pcie_rsag_allreduce_kernel<T, ngpus, false, false><<<blocks, threads, 0, stream>>>(          \
            dbuf_rd_[slot], dbuf_rd_[slot], sg_, self_sg_, work, output, rank_, size);               \
      }                                                                                             \
    }                                                                                               \
  } while (0)
    switch (world_size_) {
      case 2:
        KL(2);
        break;
      case 4:
        KL(4);
        break;
      case 6:
        KL(6);
        break;
      case 8:
        KL(8);
        break;
      default:
        throw std::runtime_error("only supports (2,4,6,8) gpus, got " + std::to_string(world_size_));
    }
#undef KL
  }

  ~PCIeAllreduce() {
    for (auto [_, ptr] : ipc_handles_) CHECK_CUDA_SUCCESS(cudaIpcCloseMemHandle(ptr));
  }
};

}  // namespace pcie_allreduce

using fptr_t = int64_t;
namespace py = pybind11;

static fptr_t init_custom_ar(const std::vector<fptr_t>& fake_ipc_ptrs, torch::Tensor& rank_data, int64_t rank) {
  int world_size = fake_ipc_ptrs.size();
  if (world_size > 8) throw std::invalid_argument("world size > 8 is not supported");
  if (world_size % 2 != 0) throw std::invalid_argument("Odd num gpus is not supported");
  if (rank < 0 || rank >= world_size) throw std::invalid_argument("invalid rank");

  pcie_allreduce::Signal* ipc_ptrs[8];
  for (int i = 0; i < world_size; i++) ipc_ptrs[i] = reinterpret_cast<pcie_allreduce::Signal*>(fake_ipc_ptrs[i]);
  return (fptr_t) new pcie_allreduce::PCIeAllreduce(ipc_ptrs, rank_data.data_ptr(), rank_data.numel(), rank, world_size);
}

static bool _is_weak_contiguous(torch::Tensor& t) {
  return t.is_contiguous() ||
         (t.storage().nbytes() - t.storage_offset() * t.element_size() == t.numel() * t.element_size());
}

static bool _env_enabled(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && std::strcmp(value, "0") != 0 && std::strcmp(value, "") != 0 &&
         std::strcmp(value, "false") != 0 && std::strcmp(value, "False") != 0;
}

static void all_reduce(
    fptr_t _fa,
    torch::Tensor& inp,
    torch::Tensor& out,
    fptr_t _reg_buffer,
    int64_t reg_buffer_sz_bytes,
    int64_t threads,
    int64_t block_limit,
    bool use_registered_input,
    bool use_grid_barrier) {
  auto fa = reinterpret_cast<pcie_allreduce::PCIeAllreduce*>(_fa);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(inp));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  bool native_bf16_reduce = _env_enabled("B12X_PCIE_BF16_NATIVE_REDUCE");

  TORCH_CHECK_EQ(inp.scalar_type(), out.scalar_type());
  TORCH_CHECK_EQ(inp.numel(), out.numel());
  TORCH_CHECK(_is_weak_contiguous(out));
  TORCH_CHECK(_is_weak_contiguous(inp));
  auto input_size = inp.numel() * inp.element_size();

  // When double-buffer is active, allreduce handles the memcpy and slot
  // alternation internally.
  void* reg_buffer;
  if (use_registered_input) {
    reg_buffer = inp.data_ptr();
  } else if (fa->dbuf_enabled_) {
    reg_buffer = inp.data_ptr();
  } else if (_reg_buffer) {
    reg_buffer = reinterpret_cast<void*>(_reg_buffer);
    TORCH_CHECK_LE(input_size, reg_buffer_sz_bytes);
    AT_CUDA_CHECK(cudaMemcpyAsync(reg_buffer, inp.data_ptr(), input_size, cudaMemcpyDeviceToDevice, stream));
  } else {
    reg_buffer = inp.data_ptr();
  }

  switch (out.scalar_type()) {
    case at::ScalarType::Float:
      fa->allreduce<float>(
          stream,
          (float*)reg_buffer,
          (float*)out.data_ptr(),
          out.numel(),
          use_registered_input,
          threads,
          block_limit,
          use_grid_barrier,
          native_bf16_reduce);
      break;
    case at::ScalarType::Half:
      fa->allreduce<half>(
          stream,
          (half*)reg_buffer,
          (half*)out.data_ptr(),
          out.numel(),
          use_registered_input,
          threads,
          block_limit,
          use_grid_barrier,
          native_bf16_reduce);
      break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case at::ScalarType::BFloat16:
      fa->allreduce<nv_bfloat16>(
          stream,
          (nv_bfloat16*)reg_buffer,
          (nv_bfloat16*)out.data_ptr(),
          out.numel(),
          use_registered_input,
          threads,
          block_limit,
          use_grid_barrier,
          native_bf16_reduce);
      break;
#endif
    default:
      throw std::runtime_error("only supports float32, float16 and bfloat16");
  }
}

static void all_reduce_rsag(
    fptr_t _fa,
    torch::Tensor& inp,
    torch::Tensor& out,
    int64_t threads,
    int64_t block_limit,
    bool use_grid_barrier) {
  auto fa = reinterpret_cast<pcie_allreduce::PCIeAllreduce*>(_fa);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(inp));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  bool native_bf16_reduce = _env_enabled("B12X_PCIE_BF16_NATIVE_REDUCE");

  TORCH_CHECK_EQ(inp.scalar_type(), out.scalar_type());
  TORCH_CHECK_EQ(inp.numel(), out.numel());
  TORCH_CHECK(_is_weak_contiguous(out));
  TORCH_CHECK(_is_weak_contiguous(inp));

  switch (out.scalar_type()) {
    case at::ScalarType::Float:
      fa->allreduce_rsag<float>(
          stream,
          (float*)inp.data_ptr(),
          (float*)out.data_ptr(),
          out.numel(),
          threads,
          block_limit,
          use_grid_barrier,
          native_bf16_reduce);
      break;
    case at::ScalarType::Half:
      fa->allreduce_rsag<half>(
          stream,
          (half*)inp.data_ptr(),
          (half*)out.data_ptr(),
          out.numel(),
          threads,
          block_limit,
          use_grid_barrier,
          native_bf16_reduce);
      break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case at::ScalarType::BFloat16:
      fa->allreduce_rsag<nv_bfloat16>(
          stream,
          (nv_bfloat16*)inp.data_ptr(),
          (nv_bfloat16*)out.data_ptr(),
          out.numel(),
          threads,
          block_limit,
          use_grid_barrier,
          native_bf16_reduce);
      break;
#endif
    default:
      throw std::runtime_error("only supports float32, float16 and bfloat16");
  }
}

static void all_reduce_rsag_buffered(
    fptr_t _fa,
    torch::Tensor& inp,
    torch::Tensor& out,
    int64_t threads,
    int64_t block_limit,
    bool use_grid_barrier) {
  auto fa = reinterpret_cast<pcie_allreduce::PCIeAllreduce*>(_fa);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(inp));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  bool native_bf16_reduce = _env_enabled("B12X_PCIE_BF16_NATIVE_REDUCE");

  TORCH_CHECK_EQ(inp.scalar_type(), out.scalar_type());
  TORCH_CHECK_EQ(inp.numel(), out.numel());
  TORCH_CHECK(_is_weak_contiguous(out));
  TORCH_CHECK(_is_weak_contiguous(inp));

  switch (out.scalar_type()) {
    case at::ScalarType::Float:
      fa->allreduce_rsag_buffered<float>(
          stream,
          (float*)inp.data_ptr(),
          (float*)out.data_ptr(),
          out.numel(),
          threads,
          block_limit,
          use_grid_barrier,
          native_bf16_reduce);
      break;
    case at::ScalarType::Half:
      fa->allreduce_rsag_buffered<half>(
          stream,
          (half*)inp.data_ptr(),
          (half*)out.data_ptr(),
          out.numel(),
          threads,
          block_limit,
          use_grid_barrier,
          native_bf16_reduce);
      break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case at::ScalarType::BFloat16:
      fa->allreduce_rsag_buffered<nv_bfloat16>(
          stream,
          (nv_bfloat16*)inp.data_ptr(),
          (nv_bfloat16*)out.data_ptr(),
          out.numel(),
          threads,
          block_limit,
          use_grid_barrier,
          native_bf16_reduce);
      break;
#endif
    default:
      throw std::runtime_error("only supports float32, float16 and bfloat16");
  }
}

static void dispose(fptr_t _fa) {
  delete reinterpret_cast<pcie_allreduce::PCIeAllreduce*>(_fa);
}

static int64_t meta_size() {
  return sizeof(pcie_allreduce::Signal);
}

static void register_buffer(fptr_t _fa, const std::vector<fptr_t>& fake_ipc_ptrs) {
  auto fa = reinterpret_cast<pcie_allreduce::PCIeAllreduce*>(_fa);
  TORCH_CHECK(fake_ipc_ptrs.size() == (size_t)fa->world_size_);
  void* ipc_ptrs[8];
  for (size_t i = 0; i < fake_ipc_ptrs.size(); i++) ipc_ptrs[i] = reinterpret_cast<void*>(fake_ipc_ptrs[i]);
  fa->register_buffer(ipc_ptrs);
}

static void register_pcie_buffers(fptr_t _fa, const std::vector<fptr_t>& ptrs0, const std::vector<fptr_t>& ptrs1) {
  auto fa = reinterpret_cast<pcie_allreduce::PCIeAllreduce*>(_fa);
  TORCH_CHECK(ptrs0.size() == (size_t)fa->world_size_);
  TORCH_CHECK(ptrs1.size() == (size_t)fa->world_size_);
  void* p0[8];
  void* p1[8];
  for (size_t i = 0; i < ptrs0.size(); i++) {
    p0[i] = reinterpret_cast<void*>(ptrs0[i]);
    p1[i] = reinterpret_cast<void*>(ptrs1[i]);
  }
  fa->register_pcie_buffers(p0, p1);
}

static std::tuple<std::vector<int64_t>, int64_t> get_tensor_ipc_meta(torch::Tensor& inp) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(inp));
  auto ptr = inp.data_ptr();
  void* base_ptr;
  if (cuPointerGetAttribute(&base_ptr, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, (CUdeviceptr)ptr) != CUDA_SUCCESS)
    throw std::runtime_error("failed to get pointer attr");

  std::string handle(sizeof(cudaIpcMemHandle_t), static_cast<char>(0));
  CHECK_CUDA_SUCCESS(cudaIpcGetMemHandle((cudaIpcMemHandle_t*)handle.data(), base_ptr));
  std::vector<int64_t> bytes = pcie_allreduce::handle_to_bytes(handle);
  int64_t offset = static_cast<int64_t>((char*)ptr - (char*)base_ptr);
  return std::make_tuple(bytes, offset);
}

static std::tuple<std::vector<int64_t>, std::vector<int64_t>> get_graph_buffer_ipc_meta(fptr_t _fa) {
  auto fa = reinterpret_cast<pcie_allreduce::PCIeAllreduce*>(_fa);
  auto [handle, offsets] = fa->get_graph_buffer_ipc_meta();
  std::vector<int64_t> bytes = pcie_allreduce::handle_to_bytes(handle);
  return std::make_tuple(bytes, offsets);
}

static void register_graph_buffers(
    fptr_t _fa, const std::vector<std::vector<int64_t>>& handles, const std::vector<std::vector<int64_t>>& offsets) {
  auto fa = reinterpret_cast<pcie_allreduce::PCIeAllreduce*>(_fa);
  std::vector<std::string> bytes;
  bytes.reserve(handles.size());
  for (size_t i = 0; i < handles.size(); i++) bytes.emplace_back(handles[i].begin(), handles[i].end());
  fa->register_graph_buffers(bytes, offsets);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init_custom_ar", &init_custom_ar, "init PCIe allreduce");
  m.def(
      "all_reduce",
      &all_reduce,
      "PCIe allreduce",
      py::arg("fa"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("reg_buffer") = 0,
      py::arg("reg_buffer_sz_bytes") = 0,
      py::arg("threads") = 512,
      py::arg("block_limit") = 36,
      py::arg("use_registered_input") = false,
      py::arg("use_grid_barrier") = false);
  m.def(
      "all_reduce_rsag",
      &all_reduce_rsag,
      "PCIe reduce-scatter/all-gather allreduce",
      py::arg("fa"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("threads") = 512,
      py::arg("block_limit") = 36,
      py::arg("use_grid_barrier") = false);
  m.def(
      "all_reduce_rsag_buffered",
      &all_reduce_rsag_buffered,
      "PCIe buffered reduce-scatter/all-gather allreduce",
      py::arg("fa"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("threads") = 512,
      py::arg("block_limit") = 36,
      py::arg("use_grid_barrier") = false);
  m.def("dispose", &dispose, "dispose PCIe allreduce");
  m.def("meta_size", &meta_size, "signal metadata size");
  m.def("register_buffer", &register_buffer, "register IPC buffer");
  m.def("register_pcie_buffers", &register_pcie_buffers, "register double-buffered IPC buffers");
  m.def("get_tensor_ipc_meta", &get_tensor_ipc_meta, "get tensor IPC meta");
  m.def("get_graph_buffer_ipc_meta", &get_graph_buffer_ipc_meta, "get graph buffer IPC meta");
  m.def("register_graph_buffers", &register_graph_buffers, "register graph buffers");
}
