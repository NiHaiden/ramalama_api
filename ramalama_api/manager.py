from __future__ import annotations

import asyncio
import json
import subprocess
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import HTTPException

from .config import Settings
from .utils import is_port_free


@dataclass
class RuntimeTarget:
    model: str
    base_url: str
    container_name: str
    managed: bool


class ModelManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = asyncio.Lock()
        self._active_target: RuntimeTarget | None = None

    async def _run_command(self, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
        result = await asyncio.to_thread(subprocess.run, args, capture_output=True, text=True, check=False)
        if check and result.returncode != 0:
            raise RuntimeError(
                "\n".join(
                    [
                        f"Command failed: {' '.join(args)}",
                        f"exit_code={result.returncode}",
                        f"stdout={result.stdout.strip()}",
                        f"stderr={result.stderr.strip()}",
                    ]
                )
            )
        return result

    async def list_models(self) -> list[dict[str, Any]]:
        result = await self._run_command([self.settings.ramalama_bin, "list", "--json"])
        return json.loads(result.stdout.strip() or "[]")

    async def list_containers(self) -> list[dict[str, Any]]:
        result = await self._run_command([self.settings.ramalama_bin, "ps", "--format", "json"])
        return json.loads(result.stdout.strip() or "[]")

    async def loaded_model(self) -> str | None:
        target = self._active_target
        if target and await self._is_healthy(target.base_url):
            return target.model
        return None

    async def current_target(self) -> RuntimeTarget | None:
        target = self._active_target
        if target and await self._is_healthy(target.base_url):
            return target
        return None

    async def unload_model(self) -> None:
        async with self._lock:
            await self._run_command(
                [self.settings.ramalama_bin, "stop", "--ignore", self.settings.managed_container_name],
                check=False,
            )
            if self._active_target and self._active_target.managed:
                self._active_target = None

    async def ensure_model_loaded(self, model: str) -> RuntimeTarget:
        async with self._lock:
            try:
                target = await self._ensure_model_loaded_locked(model)
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=500, detail=f"Failed to load model '{model}': {exc}") from exc

        return target

    async def _ensure_model_loaded_locked(self, model: str) -> RuntimeTarget:
        if self._active_target and self._active_target.model == model and await self._is_healthy(self._active_target.base_url):
            return self._active_target

        existing = await self._discover_running_target(model)
        if existing:
            self._active_target = existing
            return existing

        await self._run_command(
            [self.settings.ramalama_bin, "stop", "--ignore", self.settings.managed_container_name],
            check=False,
        )
        port = await self._find_available_port()
        await self._start_managed_model(model, port)
        target = RuntimeTarget(
            model=model,
            base_url=f"http://{self.settings.backend_host}:{port}",
            container_name=self.settings.managed_container_name,
            managed=True,
        )
        await self._wait_until_healthy(target)
        self._active_target = target
        return target

    async def _discover_running_target(self, model: str) -> RuntimeTarget | None:
        for container in await self.list_containers():
            if container.get("State") != "running":
                continue
            labels = container.get("Labels") or {}
            if labels.get("ai.ramalama.model") != model:
                continue
            port = self._extract_host_port(container)
            if not port:
                continue
            names = container.get("Names") or ["unknown"]
            target = RuntimeTarget(
                model=model,
                base_url=f"http://{self.settings.backend_host}:{port}",
                container_name=names[0],
                managed=names[0] == self.settings.managed_container_name,
            )
            if await self._is_healthy(target.base_url):
                return target
        return None

    def _extract_host_port(self, container: dict[str, Any]) -> int | None:
        for port in container.get("Ports") or []:
            host_port = port.get("host_port")
            if isinstance(host_port, int):
                return host_port
        label_port = (container.get("Labels") or {}).get("ai.ramalama.port")
        if label_port and str(label_port).isdigit():
            return int(label_port)
        return None

    async def _find_available_port(self) -> int:
        start = self.settings.preferred_backend_port
        stop = start + max(self.settings.port_scan_limit, 1)
        used = {self._extract_host_port(c) for c in await self.list_containers() if c.get("State") == "running"}
        for port in range(start, stop):
            if port in used:
                continue
            if is_port_free(port, host=self.settings.backend_host):
                return port
        raise RuntimeError("No free backend port found. Increase RAMALAMA_PORT_SCAN_LIMIT.")

    async def _start_managed_model(self, model: str, port: int) -> None:
        command = [
            self.settings.ramalama_bin,
            "serve",
            "-d",
            "-n",
            self.settings.managed_container_name,
            "--host",
            self.settings.ramalama_bind_host,
            "--image",
            self.settings.serve_image,
            "-p",
            str(port),
            model,
            *self.settings.serve_extra_args,
        ]
        await self._run_command(command)

    async def _wait_until_healthy(self, target: RuntimeTarget) -> None:
        deadline = asyncio.get_running_loop().time() + self.settings.startup_timeout_seconds
        while asyncio.get_running_loop().time() < deadline:
            if await self._is_healthy(target.base_url):
                return
            await asyncio.sleep(1)
        raise HTTPException(status_code=504, detail=f"Timed out waiting for model '{target.model}'")

    async def _is_healthy(self, base_url: str) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{base_url}/health")
                return response.status_code < 500
        except Exception:  # noqa: BLE001
            return False
