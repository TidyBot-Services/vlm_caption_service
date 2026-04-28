"""Runtime configuration loaded from environment variables."""

import os
from pathlib import Path


def _required(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(
            f"Missing required env var: {name}. "
            f"Copy .env.example to .env and fill it in, then export it before starting."
        )
    return val


PORT = int(os.environ.get("VLM_PORT", "8095"))
HOST = os.environ.get("VLM_HOST", "127.0.0.1")

LITELLM_BASE = os.environ.get(
    "LITELLM_BASE", "https://litellm.parcc.upenn.edu/v1"
)
VLM_MODEL = os.environ.get("VLM_MODEL", "unsloth/Kimi-K2.6")
LITELLM_KEY = _required("LITELLM_KEY")

REQUEST_TIMEOUT_S = float(os.environ.get("VLM_REQUEST_TIMEOUT_S", "60"))
MAX_CONCURRENT = int(os.environ.get("VLM_MAX_CONCURRENT", "8"))

CACHE_DIR = Path(os.environ.get("VLM_CACHE_DIR", str(Path.home() / ".cache" / "vlm_caption_service")))
CACHE_ENABLED = os.environ.get("VLM_CACHE", "1") != "0"

DEFAULT_PROMPT = os.environ.get(
    "VLM_DEFAULT_PROMPT",
    # Kept short and command-style — reasoning models tend to over-elaborate
    # on open-ended prompts. Caller should override with a task-specific prompt.
    "One sentence only. State: gripper open/closed, what object (if any) "
    "the gripper is holding or near, and the surface beneath the object.",
)
# Reasoning models (e.g. Kimi-K2.6) consume 300-1000 tokens internally before
# producing the visible answer. Budget generously.
DEFAULT_MAX_TOKENS = int(os.environ.get("VLM_DEFAULT_MAX_TOKENS", "2000"))
