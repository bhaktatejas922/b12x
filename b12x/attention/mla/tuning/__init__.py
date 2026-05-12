"""Tuning tables for DeepSeek-V4-Flash sparse-MLA decode.

The patched V1 sparse-decode kernel (
``deepseek_v4_kernel/_autopick_num_sm_parts``
in ``deepseek-v4-flash-sm120-worktrees/wgmma/deepseek_v4_kernel/ops.py``)
consults ``b12x.attention.mla.tuning.dsv4_split.lookup`` to pick the
``num_sm_parts`` axis on the launch grid, and falls back to
``min(8, ceil(seq_len / 4096))`` if the table is empty / unimportable.
"""

from . import dsv4_split  # noqa: F401

__all__ = ["dsv4_split"]
