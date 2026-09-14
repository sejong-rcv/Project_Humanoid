import json
from pathlib import Path

from PIL import Image

from robot_agent_monitor.vllm_adapter import OpenAiCompatibleVlmAdapter


class _Response:
    def __init__(self, body: dict[str, object]) -> None:
        self._body = json.dumps(body).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self) -> bytes:
        return self._body


def test_adapter_sends_numbered_image_and_returns_json_decision(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "pallet-numbered.jpg"
    Image.new("RGB", (16, 16), "white").save(image_path)
    captured = {}

    def opener(request, *, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data)
        return _Response(
            {
                "choices": [
                    {
                        "message": {
                            "content": "```json\n{\"status\":\"CLEAR\",\"selected_id\":\"box-001\"}\n```"
                        }
                    }
                ],
                "usage": {"completion_tokens": 12},
            }
        )

    adapter = OpenAiCompatibleVlmAdapter(
        base_url="http://127.0.0.1:8000",
        model="RadixArk/Qwen3.8-27B-NVFP4",
        artifact_root=tmp_path,
        opener=opener,
    )

    result = adapter.infer(
        {
            "image_ref": "artifact://pallet-numbered.jpg",
            "decision_kind": "PICK",
            "candidates": [{"candidate_id": "box-001"}],
            "instruction": "Select one supplied candidate_id.",
        }
    )

    assert result == {"status": "CLEAR", "selected_id": "box-001"}
    assert captured["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured["timeout"] == 30.0
    assert captured["payload"]["temperature"] == 0
    assert captured["payload"]["model"] == "RadixArk/Qwen3.8-27B-NVFP4"
    content = captured["payload"]["messages"][0]["content"]
    assert content[0]["type"] == "text"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert adapter.last_usage == {"completion_tokens": 12}


def test_adapter_rejects_artifact_path_escape(tmp_path: Path) -> None:
    adapter = OpenAiCompatibleVlmAdapter(
        base_url="http://127.0.0.1:8000",
        model="model",
        artifact_root=tmp_path,
    )

    try:
        adapter.infer({"image_ref": "artifact://../private.jpg"})
    except ValueError as error:
        assert str(error) == "image_ref escapes artifact_root"
    else:
        raise AssertionError("path escape must be rejected")
