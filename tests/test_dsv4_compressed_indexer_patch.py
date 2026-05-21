from __future__ import annotations

import contextlib
import os

from b12x.integration import dsv4_compressed_indexer_patch as patch


@contextlib.contextmanager
def _env(name: str, value: str | None):
    old = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def test_workspace_rows_stay_bucketed_when_large_prefill_reserve_is_configured():
    with _env("B12X_DSV4_COMPRESSED_INDEXER_MAX_ROWS", "8192"):
        assert patch._workspace_rows(1) == 1
        assert patch._workspace_rows(17) == 24
        assert patch._workspace_rows(32) == 32
        assert patch._workspace_rows(127) == 128
        assert patch._workspace_rows(8192) == 8192


def test_workspace_rows_stay_bucketed_after_prewarm_sets_large_reserve():
    old_min_rows = patch._WORKSPACE_MIN_ROWS
    try:
        patch._WORKSPACE_MIN_ROWS = 8192
        with _env("B12X_DSV4_COMPRESSED_INDEXER_MAX_ROWS", None):
            assert patch._workspace_rows(32) == 32
            assert patch._workspace_rows(33) == 40
    finally:
        patch._WORKSPACE_MIN_ROWS = old_min_rows
