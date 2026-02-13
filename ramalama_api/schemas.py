from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class LoadRequest(BaseModel):
    model: str


class UnloadRequest(BaseModel):
    model: str | None = None


class GenerateRequest(BaseModel):
    model: str
    prompt: str
    stream: bool = True
    system: str | None = None
    options: dict[str, Any] | None = None
    keep_alive: str | int | None = None


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    stream: bool = True
    options: dict[str, Any] | None = None
    keep_alive: str | int | None = None
