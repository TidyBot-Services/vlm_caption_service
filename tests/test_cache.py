"""Cache unit tests — no upstream calls."""

import tempfile
from pathlib import Path

from vlm_caption_server.cache import CaptionCache, cache_key


def test_key_is_stable():
    k1 = cache_key(b"image", "prompt", "model")
    k2 = cache_key(b"image", "prompt", "model")
    assert k1 == k2


def test_key_changes_with_input():
    base = cache_key(b"image", "prompt", "model")
    assert cache_key(b"other", "prompt", "model") != base
    assert cache_key(b"image", "other", "model") != base
    assert cache_key(b"image", "prompt", "other") != base


def test_cache_roundtrip(tmp_path: Path):
    cache = CaptionCache(tmp_path, enabled=True)
    key = cache_key(b"image", "prompt", "model")
    assert cache.get(key) is None
    cache.put(key, "a caption", meta={"model": "model", "ms": 100})
    assert cache.get(key) == "a caption"
    assert cache.size() == 1


def test_cache_disabled_is_noop(tmp_path: Path):
    cache = CaptionCache(tmp_path, enabled=False)
    cache.put("k", "v")
    assert cache.get("k") is None
    assert cache.size() == 0
