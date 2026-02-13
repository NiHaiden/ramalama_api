from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from .backend import post_chat_completions
from .capabilities import CapabilityService
from .config import Settings
from .manager import ModelManager
from .schemas import ChatRequest, GenerateRequest, LoadRequest, UnloadRequest
from .utils import apply_ollama_options, clean_none_values, normalize_content, utc_now


def create_ollama_router(
    *,
    manager: ModelManager,
    capabilities: CapabilityService,
    settings: Settings,
) -> APIRouter:
    router = APIRouter()

    @router.get("/health")
    async def health() -> dict[str, Any]:
        target = await manager.current_target()
        return {
            "status": "ok",
            "loaded_model": target.model if target else None,
            "backend": target.base_url if target else None,
        }

    @router.get("/api/models")
    async def api_models() -> dict[str, Any]:
        models = await manager.list_models()
        for model in models:
            name = model.get("name", "")
            vision = await capabilities.supports_vision(name)
            model["capabilities"] = {"vision": vision, "modalities": ["text", "image"] if vision else ["text"]}
        return {"models": models}

    @router.get("/api/tags")
    async def api_tags() -> dict[str, Any]:
        models = await manager.list_models()
        formatted = []
        for model in models:
            name = model.get("name", "")
            vision = await capabilities.supports_vision(name)
            formatted.append(
                {
                    "name": name,
                    "model": name,
                    "modified_at": model.get("modified"),
                    "size": model.get("size", 0),
                    "digest": "",
                    "details": {
                        "capabilities": {"vision": vision, "modalities": ["text", "image"] if vision else ["text"]},
                    },
                }
            )
        return {"models": formatted}

    @router.get("/api/ps")
    async def api_ps() -> dict[str, Any]:
        target = await manager.current_target()
        if not target:
            return {"models": []}
        return {
            "models": [
                {
                    "name": target.model,
                    "model": target.model,
                    "size": 0,
                    "size_vram": 0,
                    "expires_at": "0001-01-01T00:00:00Z",
                }
            ]
        }

    @router.post("/api/load")
    async def api_load(request: LoadRequest) -> dict[str, Any]:
        target = await manager.ensure_model_loaded(request.model)
        return {
            "status": "loaded",
            "model": target.model,
            "backend": target.base_url,
            "managed": target.managed,
        }

    @router.post("/api/unload")
    async def api_unload(_: UnloadRequest) -> dict[str, Any]:
        loaded = await manager.loaded_model()
        await manager.unload_model()
        return {"status": "unloaded", "model": loaded}

    @router.post("/api/generate")
    async def api_generate(request: GenerateRequest):
        target = await manager.ensure_model_loaded(request.model)
        messages = [{"role": "user", "content": request.prompt}]
        if request.system:
            messages.insert(0, {"role": "system", "content": request.system})

        backend_payload: dict[str, Any] = {"model": request.model, "messages": messages, "stream": False}
        apply_ollama_options(backend_payload, request.options)
        result = await post_chat_completions(settings=settings, base_url=target.base_url, payload=backend_payload)

        choice = (result.get("choices") or [{}])[0]
        usage = result.get("usage") or {}
        content = normalize_content((choice.get("message") or {}).get("content", ""))
        payload = clean_none_values(
            {
                "model": request.model,
                "created_at": utc_now(),
                "response": content,
                "done": True,
                "done_reason": choice.get("finish_reason", "stop"),
                "prompt_eval_count": usage.get("prompt_tokens"),
                "eval_count": usage.get("completion_tokens"),
            }
        )
        if not request.stream:
            return payload

        async def stream_once():
            yield json.dumps(payload) + "\n"

        return StreamingResponse(stream_once(), media_type="application/x-ndjson")

    @router.post("/api/chat")
    async def api_chat(request: ChatRequest):
        target = await manager.ensure_model_loaded(request.model)
        messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]

        backend_payload: dict[str, Any] = {"model": request.model, "messages": messages, "stream": False}
        apply_ollama_options(backend_payload, request.options)
        result = await post_chat_completions(settings=settings, base_url=target.base_url, payload=backend_payload)

        choice = (result.get("choices") or [{}])[0]
        usage = result.get("usage") or {}
        payload = clean_none_values(
            {
                "model": request.model,
                "created_at": utc_now(),
                "message": {
                    "role": "assistant",
                    "content": normalize_content((choice.get("message") or {}).get("content", "")),
                },
                "done": True,
                "done_reason": choice.get("finish_reason", "stop"),
                "prompt_eval_count": usage.get("prompt_tokens"),
                "eval_count": usage.get("completion_tokens"),
            }
        )
        if not request.stream:
            return payload

        async def stream_once():
            yield json.dumps(payload) + "\n"

        return StreamingResponse(stream_once(), media_type="application/x-ndjson")

    return router
