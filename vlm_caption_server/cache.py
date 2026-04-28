"""Disk-backed cache for caption results.

Key = sha256(image_bytes + prompt + model). Value = caption string.
Stored as one file per key under CACHE_DIR.
"""

import hashlib
import json
from pathlib import Path


def cache_key(image_bytes: bytes, prompt: str, model: str) -> str:
    h = hashlib.sha256()
    h.update(image_bytes)
    h.update(b"\x00")
    h.update(prompt.encode("utf-8"))
    h.update(b"\x00")
    h.update(model.encode("utf-8"))
    return h.hexdigest()


class CaptionCache:
    def __init__(self, cache_dir: Path, enabled: bool = True):
        self.cache_dir = cache_dir
        self.enabled = enabled
        if enabled:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> str | None:
        if not self.enabled:
            return None
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())["caption"]
        except (OSError, json.JSONDecodeError, KeyError):
            return None

    def put(self, key: str, caption: str, meta: dict | None = None) -> None:
        if not self.enabled:
            return
        payload = {"caption": caption}
        if meta:
            payload["meta"] = meta
        try:
            self._path(key).write_text(json.dumps(payload))
        except OSError:
            pass  # cache write is best-effort

    def size(self) -> int:
        if not self.enabled or not self.cache_dir.exists():
            return 0
        return sum(1 for _ in self.cache_dir.glob("*.json"))
