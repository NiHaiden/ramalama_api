# RamaLama Ollama/OpenAI-Compatible API

FastAPI wrapper that exposes:

- Ollama-style endpoints (`/api/*`)
- OpenAI-compatible endpoints (`/v1/*`)

It manages model lifecycle via `ramalama`, auto-loads models on request, reuses already running model containers when possible, and publishes simple vision capability metadata.

## Key behavior

- Lists local models via API.
- On request for a model:
  - Reuses an already running RamaLama container for that model (any container name), or
  - Starts its own managed container (`ramalama-ollama-bridge` by default).
- Avoids port collisions by scanning for a free backend port.
- Uses image `docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv` by default for managed model launches.
- Detects and exposes `vision` capability per model (heuristic + `ramalama inspect --all --json`).
- Publishes model modalities (`["text"]` or `["text","image"]`) in model listing endpoints.

## Install

```bash
uv sync
```

## Run

```bash
uv run python main.py
```

API defaults:

- Host: `0.0.0.0`
- Port: `11434`

## Environment variables

- `API_HOST` (default: `0.0.0.0`)
- `API_PORT` (default: `11434`)
- `RAMALAMA_BIN` (default: `ramalama`)
- `RAMALAMA_CONTAINER_NAME` (default: `ramalama-ollama-bridge`)
- `RAMALAMA_BIND_HOST` (default: `0.0.0.0`)
- `RAMALAMA_BACKEND_HOST` (default: `127.0.0.1`)
- `RAMALAMA_BACKEND_PORT` (preferred start port, default: `8080`)
- `RAMALAMA_PORT_SCAN_LIMIT` (default: `100`)
- `RAMALAMA_SERVE_IMAGE` (default: `docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv`)
- `RAMALAMA_SERVE_EXTRA_ARGS` (default: empty)
- `RAMALAMA_STARTUP_TIMEOUT` (default: `180`)
- `RAMALAMA_REQUEST_TIMEOUT` (default: `300`)

## Endpoints

### Ollama-style

- `GET /health`
- `GET /api/models`
- `GET /api/tags`
- `GET /api/ps`
- `POST /api/load`
- `POST /api/unload`
- `POST /api/generate`
- `POST /api/chat`

### OpenAI-compatible

- `GET /v1/models`
- `GET /models` (alias)
- `POST /v1/chat/completions`
- `POST /v1/completions`

> Streaming currently emits a single final chunk (`NDJSON` for Ollama endpoints, `SSE` for OpenAI endpoints).

## Examples

List models:

```bash
curl -s http://127.0.0.1:11434/v1/models
```

OpenAI chat completion:

```bash
curl -s http://127.0.0.1:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"hf://unsloth/LFM2.5-1.2B-Thinking-GGUF:BF16",
    "messages":[{"role":"user","content":"Say hello in one sentence."}],
    "stream":false
  }'
```

Ollama generate:

```bash
curl -s http://127.0.0.1:11434/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"ollama://library/qwen3:1.7b","prompt":"Hello","stream":false}'
```
