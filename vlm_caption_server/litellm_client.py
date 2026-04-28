"""Forwarder to a multimodal LiteLLM endpoint.

Sends image + text via the OpenAI chat-completions schema. Auth header is
attached at request time from LITELLM_KEY (never logged or echoed).
"""

import base64

import httpx

from . import config


def _data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(image_bytes).decode('ascii')}"


def _build_body(image_bytes: bytes, prompt: str, model: str, max_tokens: int) -> dict:
    return {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _data_url(image_bytes)}},
                ],
            }
        ],
    }


async def caption_one(
    client: httpx.AsyncClient,
    image_bytes: bytes,
    prompt: str,
    model: str | None = None,
    max_tokens: int | None = None,
) -> str:
    model = model or config.VLM_MODEL
    max_tokens = max_tokens or config.DEFAULT_MAX_TOKENS

    body = _build_body(image_bytes, prompt, model, max_tokens)
    resp = await client.post(
        f"{config.LITELLM_BASE}/chat/completions",
        json=body,
        headers={
            "Authorization": f"Bearer {config.LITELLM_KEY}",
            "Content-Type": "application/json",
        },
        timeout=config.REQUEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    data = resp.json()
    msg = data["choices"][0]["message"]
    # Reasoning models (e.g. Kimi-K2.6 via vLLM) emit the answer in
    # `reasoning_content` when the response gets cut off before `content`
    # is finalized. Treat reasoning text as a valid fallback so we always
    # return something useful instead of erroring on missing `content`.
    text = msg.get("content") or msg.get("reasoning_content") or ""
    return text.strip()
