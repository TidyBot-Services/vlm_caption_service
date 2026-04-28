"""FastAPI app: POST /caption, POST /caption_batch, GET /health."""

import asyncio
import base64
import time
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config
from .cache import CaptionCache, cache_key
from .litellm_client import caption_one


app = FastAPI(title="vlm_caption_server", version="0.1.0")
_cache = CaptionCache(config.CACHE_DIR, enabled=config.CACHE_ENABLED)
_sem = asyncio.Semaphore(config.MAX_CONCURRENT)
_client: httpx.AsyncClient | None = None


@app.on_event("startup")
async def _startup():
    global _client
    _client = httpx.AsyncClient()


@app.on_event("shutdown")
async def _shutdown():
    if _client is not None:
        await _client.aclose()


class CaptionRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded image bytes (jpg or png).")
    prompt: str | None = Field(None, description="Override the default captioning prompt.")
    model: str | None = Field(None, description="Override the default VLM model id.")
    max_tokens: int | None = Field(None, description="Override default response cap.")


class CaptionResponse(BaseModel):
    caption: str
    cached: bool
    model: str
    ms: int


def _decode_image(b64: str) -> bytes:
    try:
        return base64.b64decode(b64, validate=False)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"invalid base64 image: {e}")


async def _caption_with_cache(
    image_bytes: bytes,
    prompt: str,
    model: str,
    max_tokens: int,
) -> tuple[str, bool, int]:
    """Returns (caption, was_cached, latency_ms)."""
    key = cache_key(image_bytes, prompt, model)
    cached = _cache.get(key)
    if cached is not None:
        return cached, True, 0

    t0 = time.monotonic()
    async with _sem:
        assert _client is not None
        caption = await caption_one(_client, image_bytes, prompt, model, max_tokens)
    ms = int((time.monotonic() - t0) * 1000)

    _cache.put(key, caption, meta={"model": model, "ms": ms})
    return caption, False, ms


@app.post("/caption", response_model=CaptionResponse)
async def caption_endpoint(req: CaptionRequest):
    image_bytes = _decode_image(req.image)
    prompt = req.prompt or config.DEFAULT_PROMPT
    model = req.model or config.VLM_MODEL
    max_tokens = req.max_tokens or config.DEFAULT_MAX_TOKENS

    try:
        caption, cached, ms = await _caption_with_cache(image_bytes, prompt, model, max_tokens)
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"upstream {e.response.status_code}: {e.response.text[:200]}")
    except httpx.RequestError as e:
        raise HTTPException(status_code=504, detail=f"upstream error: {e}")
    return CaptionResponse(caption=caption, cached=cached, model=model, ms=ms)


@app.post("/caption_batch")
async def caption_batch_endpoint(reqs: list[CaptionRequest]) -> list[dict[str, Any]]:
    """Caption multiple frames concurrently. Returns list aligned with input order.

    Per-item failures don't fail the batch — failed items get {"error": "..."}.
    """
    async def _one(req: CaptionRequest) -> dict[str, Any]:
        try:
            image_bytes = _decode_image(req.image)
            prompt = req.prompt or config.DEFAULT_PROMPT
            model = req.model or config.VLM_MODEL
            max_tokens = req.max_tokens or config.DEFAULT_MAX_TOKENS
            caption, cached, ms = await _caption_with_cache(image_bytes, prompt, model, max_tokens)
            return {"caption": caption, "cached": cached, "model": model, "ms": ms}
        except HTTPException as e:
            return {"error": e.detail}
        except httpx.HTTPStatusError as e:
            return {"error": f"upstream {e.response.status_code}: {e.response.text[:200]}"}
        except httpx.RequestError as e:
            return {"error": f"upstream error: {e}"}

    return await asyncio.gather(*[_one(r) for r in reqs])


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model": config.VLM_MODEL,
        "endpoint": config.LITELLM_BASE,
        "cache_size": _cache.size(),
        "cache_enabled": config.CACHE_ENABLED,
    }
