"""Download the evaluated RoboJev release without modifying other Python environments."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "josefchen/RoboJev-27B"
MODEL_REVISION = "e089a9b69a365744b80765057d86583647af95a9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=args.output,
        allow_patterns=[
            "*.json", "*.safetensors", "*.jinja", "*.txt",
            "robojev.py", "robojev_grade.py", "README.md", "LICENSE",
        ],
        max_workers=4,
    )
    (args.output / "download_revision.json").write_text(
        json.dumps({"model_id": MODEL_ID, "revision": MODEL_REVISION}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
