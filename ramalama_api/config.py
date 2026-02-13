from __future__ import annotations

import os
import shlex
from dataclasses import dataclass


DEFAULT_IMAGE = "docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv"


@dataclass(frozen=True)
class Settings:
    ramalama_bin: str = os.getenv("RAMALAMA_BIN", "ramalama")
    managed_container_name: str = os.getenv("RAMALAMA_CONTAINER_NAME", "ramalama-ollama-bridge")
    ramalama_bind_host: str = os.getenv("RAMALAMA_BIND_HOST", "0.0.0.0")
    backend_host: str = os.getenv("RAMALAMA_BACKEND_HOST", "127.0.0.1")
    preferred_backend_port: int = int(os.getenv("RAMALAMA_BACKEND_PORT", "8080"))
    startup_timeout_seconds: float = float(os.getenv("RAMALAMA_STARTUP_TIMEOUT", "180"))
    request_timeout_seconds: float = float(os.getenv("RAMALAMA_REQUEST_TIMEOUT", "300"))
    serve_image: str = os.getenv("RAMALAMA_SERVE_IMAGE", DEFAULT_IMAGE)
    port_scan_limit: int = int(os.getenv("RAMALAMA_PORT_SCAN_LIMIT", "100"))
    serve_extra_args: tuple[str, ...] = tuple(shlex.split(os.getenv("RAMALAMA_SERVE_EXTRA_ARGS", "")))

    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "11434"))
