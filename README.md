# vlm_caption_service

Thin HTTP service that wraps a multimodal LLM endpoint (default: Kimi-K2.6 via Penn LiteLLM) and exposes a stable `/caption` API. Used by the TidyBot evaluator to caption robot camera frames so a text-only LLM (e.g. DeepSeek V4 Flash) can reason about visual evidence.

## Why a service (vs. inlining the call)

- **Auth isolation** — `LITELLM_KEY` lives in the service's environment, never in caller code or git.
- **Caching** — sha256(image + prompt + model) keyed disk cache; eval re-runs are free.
- **Single switch point** — change the upstream model in one config; all callers stay the same.
- **Multi-caller ready** — evaluator now, dev agent / skill runtime later, all share one endpoint and one cache.

## Quick start

```bash
git clone https://github.com/TidyBot-Services/vlm_caption_service
cd vlm_caption_service
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and paste your LITELLM_KEY (do NOT commit this file).

set -a && source .env && set +a
python3 -m vlm_caption_server
# Listening on http://127.0.0.1:8095
```

## API

### `POST /caption`

Caption a single image.

```bash
curl -X POST http://localhost:8095/caption \
  -H "Content-Type: application/json" \
  -d "$(python3 -c '
import base64, json
img = open("frame.jpg", "rb").read()
print(json.dumps({
  "image": base64.b64encode(img).decode(),
  "prompt": "Describe gripper state and object positions in 1 sentence."
}))')"
```

Response:
```json
{
  "caption": "The robot's gripper is open and approaching a yogurt container on the counter.",
  "cached": false,
  "model": "unsloth/Kimi-K2.6",
  "ms": 842
}
```

### `POST /caption_batch`

Caption many frames concurrently. The server fans out up to `VLM_MAX_CONCURRENT` requests in parallel. Returns a list aligned with the input order. Per-item failures don't fail the batch — failed items have an `error` field instead of `caption`.

```bash
curl -X POST http://localhost:8095/caption_batch \
  -H "Content-Type: application/json" \
  -d '[{"image": "<b64>", "prompt": "..."}, {"image": "<b64>"}]'
```

### `GET /health`

```json
{"ok": true, "model": "unsloth/Kimi-K2.6", "endpoint": "https://...", "cache_size": 42, "cache_enabled": true}
```

## Configuration

All via env (see `.env.example`). The only required var is `LITELLM_KEY`. Other settings have sensible defaults.

| Env var | Default | Notes |
|---|---|---|
| `LITELLM_KEY` | (required) | Bearer token for the upstream endpoint. |
| `LITELLM_BASE` | `https://litellm.parcc.upenn.edu/v1` | Base URL up to and including `/v1`. |
| `VLM_MODEL` | `unsloth/Kimi-K2.6` | Any multimodal model id available on the endpoint. |
| `VLM_PORT` | `8095` | |
| `VLM_HOST` | `127.0.0.1` | Use `0.0.0.0` if you need remote access. |
| `VLM_REQUEST_TIMEOUT_S` | `60` | Per-request upstream timeout. |
| `VLM_MAX_CONCURRENT` | `8` | Concurrent upstream requests across all callers. |
| `VLM_CACHE_DIR` | `~/.cache/vlm_caption_service` | One file per cached caption. |
| `VLM_CACHE` | `1` | Set to `0` to disable cache (useful when iterating on prompts). |
| `VLM_DEFAULT_PROMPT` | (robot-frame prompt) | Used when caller passes no `prompt`. |
| `VLM_DEFAULT_MAX_TOKENS` | `2000` | Reasoning models (e.g. Kimi-K2.6) consume 300-1500 tokens of internal reasoning before producing the visible answer. Budget generously. |

## Notes on reasoning models

Kimi-K2.6 (and similar reasoning-tuned models) emit their final answer in `message.reasoning_content` rather than `message.content` when the response is truncated. The client falls back to `reasoning_content` so callers always get *something* back, but a too-tight `max_tokens` will cause the answer to leak partially-reasoned text instead of a clean final sentence.

Symptoms of an under-budgeted call:
- Caption starts with "The user wants...", "Let me analyze...", "Looking at the image..."
- Caption is cut mid-sentence

Mitigations:
- Raise `max_tokens` per-request, or `VLM_DEFAULT_MAX_TOKENS` (env).
- Use a tight, command-style prompt ("One sentence only. State X, Y, Z."). Open-ended prompts make reasoning models think longer.

For non-reasoning multimodal models, 200-300 `max_tokens` is plenty; this section doesn't apply.

## Security notes

- **Never commit `.env`.** It's gitignored. Verify with `git status` before pushing.
- The service binds `127.0.0.1` by default. Don't switch to `0.0.0.0` on a public network without adding auth in front (e.g. an SSH tunnel, a reverse proxy with a shared secret, or Tailscale).
- Cached captions are plaintext on disk under `VLM_CACHE_DIR`. If your prompts or images are sensitive, point the cache at an encrypted volume.

## Development

```bash
pip install -r requirements.txt pytest pytest-asyncio
pytest tests/
```
