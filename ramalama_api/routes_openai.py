from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from .backend import post_chat_completions
from .capabilities import CapabilityService
from .config import Settings
from .manager import ModelManager
from .utils import clean_none_values, epoch_now, normalize_content, normalize_prompt, parse_modified_to_epoch


def create_openai_router(
    *,
    manager: ModelManager,
    capabilities: CapabilityService,
    settings: Settings,
) -> APIRouter:
    router = APIRouter()

    async def _openai_models_payload() -> dict[str, Any]:
        models = await manager.list_models()
        data = []
        for model in models:
            name = model.get("name", "")
            vision = await capabilities.supports_vision(name)
            data.append(
                {
                    "id": name,
                    "object": "model",
                    "created": parse_modified_to_epoch(model.get("modified")),
                    "owned_by": "ramalama",
                    "capabilities": {"vision": vision},
                    "modalities": ["text", "image"] if vision else ["text"],
                }
            )
        return {"object": "list", "data": data}

    @router.get("/v1/models")
    async def openai_models() -> dict[str, Any]:
        return await _openai_models_payload()

    @router.get("/models")
    async def openai_models_alias() -> dict[str, Any]:
        return await _openai_models_payload()

    @router.post("/v1/chat/completions")
    async def openai_chat_completions(payload: dict[str, Any]):
        model = payload.get("model")
        if not model:
            raise HTTPException(status_code=400, detail="'model' is required")

        target = await manager.ensure_model_loaded(str(model))
        upstream_payload = dict(payload)
        stream = bool(upstream_payload.get("stream", False))
        upstream_payload["stream"] = False
        result = await post_chat_completions(settings=settings, base_url=target.base_url, payload=upstream_payload)

        if not stream:
            return result

        choice = (result.get("choices") or [{}])[0]
        content = normalize_content((choice.get("message") or {}).get("content", ""))
        finish_reason = choice.get("finish_reason", "stop")
        response_id = str(result.get("id") or f"chatcmpl-{uuid.uuid4().hex}")
        created = int(result.get("created", epoch_now()))

        async def sse_stream():
            first = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": str(result.get("model", model)),
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
            }
            final = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": str(result.get("model", model)),
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_stream(), media_type="text/event-stream")

    @router.post("/v1/completions")
    async def openai_completions(payload: dict[str, Any]):
        model = payload.get("model")
        if not model:
            raise HTTPException(status_code=400, detail="'model' is required")

        target = await manager.ensure_model_loaded(str(model))
        backend_payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": normalize_prompt(payload.get("prompt", ""))}],
            "stream": False,
        }
        for key in ("temperature", "top_p", "presence_penalty", "frequency_penalty", "max_tokens"):
            if key in payload and payload[key] is not None:
                backend_payload[key] = payload[key]

        result = await post_chat_completions(settings=settings, base_url=target.base_url, payload=backend_payload)
        choice = (result.get("choices") or [{}])[0]
        usage = result.get("usage")
        text = normalize_content((choice.get("message") or {}).get("content", ""))
        finish_reason = choice.get("finish_reason", "stop")
        completion_id = f"cmpl-{uuid.uuid4().hex}"

        response = clean_none_values(
            {
                "id": completion_id,
                "object": "text_completion",
                "created": int(result.get("created", epoch_now())),
                "model": str(model),
                "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish_reason}],
                "usage": usage,
            }
        )
        if not bool(payload.get("stream", False)):
            return response

        async def sse_stream():
            chunk = {
                "id": completion_id,
                "object": "text_completion",
                "created": response["created"],
                "model": str(model),
                "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish_reason}],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_stream(), media_type="text/event-stream")

    return router
