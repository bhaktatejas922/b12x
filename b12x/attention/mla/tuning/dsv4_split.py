"""Split-KV tuning table for the patched V1 sparse-decode kernel.

Consumed by ``deepseek_v4_kernel/_autopick_num_sm_parts`` in the V1 kernel
project. Populated by ``b12x/scripts/sweep_dsv4_split.py``.

Edit surface for the ``split-kv-tune`` agent role: only the ``_TUNING_TABLE``
dict below. The ``lookup`` function shape is fixed.
"""

from __future__ import annotations

from typing import Optional


# Shape key: (topk_bucket, seq_len_bucket, num_q_heads_bucket).
# Buckets chosen to cover the DSv4-Flash decode regime.
#
# ``topk_bucket`` ∈ {64, 256, 512, 2048, 8192}
# ``seq_len_bucket`` ∈ {1024, 4096, 8192, 32768, 131072, 393216} (tokens)
# ``num_q_heads_bucket`` ∈ {64, 128}
#
# Value: best ``num_sm_parts`` ∈ {1, 2, 4, 8} measured on 4× RTX PRO 6000.
#
# Empty by default; the V1 kernel falls back to ``min(8, ceil(seq_len/4096))``
# when ``lookup`` returns ``None``.
_TUNING_TABLE: dict[tuple[int, int, int], int] = {
    # populated by b12x/scripts/sweep_dsv4_split.py — agent edit surface
}




_TOPK_BUCKETS = (64, 256, 512, 2048, 8192)
_SEQ_LEN_BUCKETS = (1024, 4096, 8192, 32768, 131072, 393216)
_NUM_Q_HEADS_BUCKETS = (64, 128)


def _bucket(value: int, ladder: tuple[int, ...]) -> int:
    """Snap ``value`` UP to the nearest ladder rung. Below smallest → smallest;
    above largest → largest.
    """
    for r in ladder:
        if value <= r:
            return r
    return ladder[-1]


def lookup(
    topk: Optional[int] = None,
    seq_len: Optional[int] = None,
    batch: Optional[int] = None,
    num_q_heads: Optional[int] = None,
) -> Optional[int]:
    """Return the tuned ``num_sm_parts`` for this shape, or ``None`` if the
    table doesn't cover it (the V1 kernel will fall back to its formula).

    The V1 kernel passes ``topk`` always, and ``seq_len/batch/num_q_heads``
    when they're available at the call site. Missing fields snap to the
    smallest bucket so that an under-specified query still returns *something*
    once the table has any entries.
    """
    if not _TUNING_TABLE:
        return None
    topk_b = _bucket(topk or 0, _TOPK_BUCKETS)
    seq_len_b = _bucket(seq_len or 0, _SEQ_LEN_BUCKETS)
    nh_b = _bucket(num_q_heads or 64, _NUM_Q_HEADS_BUCKETS)
    return _TUNING_TABLE.get((topk_b, seq_len_b, nh_b))


def all_buckets() -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Used by the sweep harness to enumerate (topk, seq_len, num_q_heads)
    sweep points consistent with this table's keying scheme.
    """
    return (_TOPK_BUCKETS, _SEQ_LEN_BUCKETS, _NUM_Q_HEADS_BUCKETS)
