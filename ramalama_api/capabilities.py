from __future__ import annotations

import asyncio
import json
import subprocess

from .config import Settings


class CapabilityService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._vision_cache: dict[str, bool] = {}

    async def supports_vision(self, model: str) -> bool:
        if model in self._vision_cache:
            return self._vision_cache[model]

        hinted = any(token in model.lower() for token in ("vision", "-vl", "llava", "image"))
        if hinted:
            self._vision_cache[model] = True
            return True

        try:
            result = await asyncio.to_thread(
                subprocess.run,
                [self.settings.ramalama_bin, "inspect", "--all", "--json", model],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip())
            inspected = json.loads(result.stdout)
        except Exception:  # noqa: BLE001
            self._vision_cache[model] = False
            return False

        metadata = (inspected.get("Metadata") or {}).get("data") or {}
        tags = metadata.get("general.tags") or []
        if isinstance(tags, str):
            tags = [tags]
        tags_text = " ".join(str(tag).lower() for tag in tags)
        template = str(metadata.get("tokenizer.chat_template", "")).lower()

        vision = (
            "image-text-to-text" in tags_text
            or "vision" in tags_text
            or "<image>" in template
            or "image" in template
        )
        self._vision_cache[model] = vision
        return vision
