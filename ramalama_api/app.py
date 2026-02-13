from __future__ import annotations

from fastapi import FastAPI

from .capabilities import CapabilityService
from .config import Settings
from .manager import ModelManager
from .routes_ollama import create_ollama_router
from .routes_openai import create_openai_router


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or Settings()
    manager = ModelManager(resolved)
    capabilities = CapabilityService(resolved)

    app = FastAPI(title="RamaLama Ollama/OpenAI API", version="0.2.0")
    app.include_router(create_ollama_router(manager=manager, capabilities=capabilities, settings=resolved))
    app.include_router(create_openai_router(manager=manager, capabilities=capabilities, settings=resolved))
    return app
