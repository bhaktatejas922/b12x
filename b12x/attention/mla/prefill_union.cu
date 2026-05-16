#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int kRows4 = 4;
constexpr int kMaxWidth = 512;
constexpr int kHashSize = 4096;
constexpr int kThreads = 256;

__device__ __forceinline__ int hash_slot(int token) {
    return (static_cast<unsigned int>(token) * 2654435761u) & (kHashSize - 1);
}

__global__ void build_rows4_union_kernel(
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ active_counts,
    int rows,
    int width,
    int32_t* __restrict__ union_indices,
    int32_t* __restrict__ union_masks,
    int32_t* __restrict__ union_counts) {
    extern __shared__ int32_t smem[];
    int32_t* hash_tokens = smem;
    int32_t* hash_positions = hash_tokens + kHashSize;
    int32_t* count_ptr = hash_positions + kHashSize;

    const int tid = threadIdx.x;
    const int group = blockIdx.x;
    const int row_base = group * kRows4;
    const int union_width = kRows4 * width;
    const int union_base = group * union_width;

    for (int i = tid; i < kHashSize; i += blockDim.x) {
        hash_tokens[i] = -1;
        hash_positions[i] = -1;
    }
    for (int i = tid; i < union_width; i += blockDim.x) {
        union_indices[union_base + i] = -1;
        union_masks[union_base + i] = 0;
    }
    if (tid == 0) {
        *count_ptr = 0;
    }
    __syncthreads();

    const int total = kRows4 * width;
    for (int cand = tid; cand < total; cand += blockDim.x) {
        const int row_local = cand / width;
        const int col = cand - row_local * width;
        const int row = row_base + row_local;
        if (row >= rows) {
            continue;
        }
        int active = active_counts == nullptr ? width : active_counts[row];
        active = max(0, min(active, width));
        if (col >= active) {
            continue;
        }
        const int token = page_table[row * width + col];
        if (token < 0) {
            continue;
        }
        const int row_bit = 1 << row_local;
        int slot = hash_slot(token);
        #pragma unroll 1
        for (int probe = 0; probe < kHashSize; ++probe) {
            const int old = atomicCAS(&hash_tokens[slot], -1, token);
            if (old == -1) {
                const int pos = atomicAdd(count_ptr, 1);
                if (pos < union_width) {
                    union_indices[union_base + pos] = token;
                    __threadfence_block();
                    atomicExch(&hash_positions[slot], pos);
                    atomicOr(&union_masks[union_base + pos], row_bit);
                } else {
                    atomicExch(&hash_positions[slot], union_width);
                }
                break;
            }
            if (old == token) {
                int pos = atomicAdd(&hash_positions[slot], 0);
                while (pos < 0) {
                    pos = atomicAdd(&hash_positions[slot], 0);
                }
                if (pos < union_width) {
                    atomicOr(&union_masks[union_base + pos], row_bit);
                }
                break;
            }
            slot = (slot + 1) & (kHashSize - 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int count = min(*count_ptr, union_width);
        union_counts[group] = count;
    }
}

void check_int32_cuda_2d(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
    TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name, " must be int32");
    TORCH_CHECK(tensor.dim() == 2, name, " must be rank-2");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_int32_cuda_1d(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
    TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name, " must be int32");
    TORCH_CHECK(tensor.dim() == 1, name, " must be rank-1");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void build_rows4_union_into(torch::Tensor page_table,
                            torch::Tensor active_counts,
                            torch::Tensor union_indices,
                            torch::Tensor union_masks,
                            torch::Tensor union_counts) {
    check_int32_cuda_2d(page_table, "page_table");
    check_int32_cuda_1d(active_counts, "active_counts");
    check_int32_cuda_2d(union_indices, "union_indices");
    check_int32_cuda_2d(union_masks, "union_masks");
    check_int32_cuda_1d(union_counts, "union_counts");
    TORCH_CHECK(active_counts.device() == page_table.device(),
                "active_counts must be on the same device as page_table");
    TORCH_CHECK(union_indices.device() == page_table.device(),
                "union_indices must be on the same device as page_table");
    TORCH_CHECK(union_masks.device() == page_table.device(),
                "union_masks must be on the same device as page_table");
    TORCH_CHECK(union_counts.device() == page_table.device(),
                "union_counts must be on the same device as page_table");

    const int rows = static_cast<int>(page_table.size(0));
    const int width = static_cast<int>(page_table.size(1));
    TORCH_CHECK(width > 0 && width <= kMaxWidth,
                "rows4 union builder supports 1 <= width <= ",
                kMaxWidth, ", got ", width);
    TORCH_CHECK(rows % kRows4 == 0,
                "rows4 union builder requires rows multiple of 4, got ", rows);
    TORCH_CHECK(active_counts.size(0) == rows,
                "active_counts length must match page_table rows");

    const int groups = rows / kRows4;
    const int union_width = kRows4 * width;
    TORCH_CHECK(union_indices.size(0) == groups && union_indices.size(1) == union_width,
                "union_indices must be int32[", groups, ",", union_width, "]");
    TORCH_CHECK(union_masks.size(0) == groups && union_masks.size(1) == union_width,
                "union_masks must be int32[", groups, ",", union_width, "]");
    TORCH_CHECK(union_counts.size(0) == groups,
                "union_counts must be int32[", groups, "]");

    const size_t smem_bytes = (2 * kHashSize + 1) * sizeof(int32_t);
    auto stream = at::cuda::getCurrentCUDAStream();
    build_rows4_union_kernel<<<groups, kThreads, smem_bytes, stream>>>(
        page_table.data_ptr<int32_t>(),
        active_counts.data_ptr<int32_t>(),
        rows,
        width,
        union_indices.data_ptr<int32_t>(),
        union_masks.data_ptr<int32_t>(),
        union_counts.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> build_rows4_union(torch::Tensor page_table,
                                             torch::Tensor active_counts) {
    check_int32_cuda_2d(page_table, "page_table");
    check_int32_cuda_1d(active_counts, "active_counts");

    const int rows = static_cast<int>(page_table.size(0));
    const int width = static_cast<int>(page_table.size(1));
    TORCH_CHECK(width > 0 && width <= kMaxWidth,
                "rows4 union builder supports 1 <= width <= ",
                kMaxWidth, ", got ", width);
    TORCH_CHECK(rows % kRows4 == 0,
                "rows4 union builder requires rows multiple of 4, got ", rows);
    TORCH_CHECK(active_counts.size(0) == rows,
                "active_counts length must match page_table rows");

    const int groups = rows / kRows4;
    const int union_width = kRows4 * width;
    auto opts = page_table.options();
    auto union_indices = torch::empty({groups, union_width}, opts);
    auto union_masks = torch::empty({groups, union_width}, opts);
    auto union_counts = torch::empty({groups}, opts);

    build_rows4_union_into(
        page_table, active_counts, union_indices, union_masks, union_counts);
    return {union_indices, union_masks, union_counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("build_rows4_union", &build_rows4_union,
          "Build DSv4 rows4 sparse-MLA union tables");
    m.def("build_rows4_union_into", &build_rows4_union_into,
          "Build DSv4 rows4 sparse-MLA union tables into preallocated tensors");
}
