from __future__ import annotations

import datetime as dt
import json
import socket
from typing import Any


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat().replace("+00:00", "Z")


def epoch_now() -> int:
    return int(dt.datetime.now(dt.UTC).timestamp())


def parse_modified_to_epoch(value: Any) -> int:
    if not value:
        return epoch_now()

    try:
        parsed = dt.datetime.fromisoformat(str(value))
    except ValueError:
        return epoch_now()

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return int(parsed.timestamp())


def normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def normalize_prompt(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "".join(str(item) for item in prompt)
    return str(prompt)


def clean_none_values(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if v is not None}


def apply_ollama_options(payload: dict[str, Any], options: dict[str, Any] | None) -> None:
    if not options:
        return

    temperature = options.get("temperature", options.get("temp"))
    if temperature is not None:
        payload["temperature"] = temperature

    max_tokens = options.get("num_predict", options.get("max_tokens"))
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    for key in ("top_p", "presence_penalty", "frequency_penalty"):
        if key in options:
            payload[key] = options[key]


def is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False
