from __future__ import annotations

from typing import Any

import httpx
from fastapi import HTTPException

from .config import Settings


async def post_chat_completions(
    *,
    settings: Settings,
    base_url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    timeout = httpx.Timeout(settings.request_timeout_seconds)
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(f"{base_url}/v1/chat/completions", json=payload)

    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Backend returned {response.status_code}: {response.text}")
    return response.json()
