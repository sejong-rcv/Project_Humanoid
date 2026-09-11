"""OpenAI-compatible image adapter for a loopback or tunneled vLLM server."""

from __future__ import annotations

import base64
import json
import mimetypes
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable


class VlmAdapterError(RuntimeError):
    pass


class OpenAiCompatibleVlmAdapter:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        artifact_root: Path,
        timeout_s: float = 30.0,
        max_tokens: int = 400,
        opener: Callable[..., object] = urllib.request.urlopen,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
        self._model = model
        self._artifact_root = artifact_root.resolve()
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._opener = opener
        self.last_usage: dict[str, object] | None = None

    def infer(self, payload: dict[str, object]) -> dict[str, object]:
        image_ref = payload.get("image_ref")
        if not isinstance(image_ref, str) or not image_ref.startswith("artifact://"):
            raise ValueError("image_ref must use artifact://")
        relative_path = image_ref.removeprefix("artifact://")
        image_path = (self._artifact_root / relative_path).resolve()
        if not image_path.is_relative_to(self._artifact_root):
            raise ValueError("image_ref escapes artifact_root")
        if not image_path.is_file():
            raise VlmAdapterError(f"numbered image does not exist: {relative_path}")

        model_payload = dict(payload)
        model_payload.pop("image_ref")
        prompt = (
            "Return exactly one JSON object and no prose. Use only IDs supplied "
            "in this request. Return an UNKNOWN status when the image is insufficient.\n"
            + json.dumps(model_payload, ensure_ascii=False, separators=(",", ":"))
        )
        request_body = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": _image_data_url(image_path)},
                        },
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": self._max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            self._endpoint,
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._opener(request, timeout=self._timeout_s) as response:
                body = json.loads(response.read())
            content = body["choices"][0]["message"]["content"]
            result = json.loads(_strip_code_fence(content))
        except (
            urllib.error.URLError,
            OSError,
            json.JSONDecodeError,
            KeyError,
            IndexError,
            TypeError,
        ) as error:
            raise VlmAdapterError(str(error)) from error
        if not isinstance(result, dict):
            raise VlmAdapterError("VLM response must be a JSON object")
        usage = body.get("usage")
        self.last_usage = usage if isinstance(usage, dict) else None
        return result


def _image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _strip_code_fence(content: str) -> str:
    stripped = content.strip()
    if not stripped.startswith("```"):
        return stripped
    first_newline = stripped.find("\n")
    if first_newline < 0 or not stripped.endswith("```"):
        return stripped
    return stripped[first_newline + 1 : -3].strip()
