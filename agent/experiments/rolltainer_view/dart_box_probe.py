"""Read-only right-eye capture and official DART text-only detection probe."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "DART"))
from demo_multiclass import run_multiclass_inference


def main():
    out = ROOT / ("dart_right_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    env = dict(os.environ, CYCLONEDDS_URI="file://" + str(ROOT / "capture_dds.xml"))
    if len(sys.argv) > 1:
        source = Path(sys.argv[1]).resolve()
        im = Image.open(source)
        im.save(out / "right.png")
        capture_metadata = "REPLAY: " + str(source)
        crop = None
    else:
        capture = subprocess.run(
            [str(ROOT / "capture_rgb"), str(out / "stereo.jpg"), "eyes_stereo"],
            env=env, capture_output=True, text=True, check=True,
        )
        im = Image.open(out / "stereo.jpg")
        assert im.width % 2 == 0
        crop = [0, 0, im.width // 2, im.height]
        im.crop(crop).save(out / "right.png")
        capture_metadata = capture.stdout.strip()
    checkpoint = Path("/home/tjkim/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt")
    manifest = {
        "authority": "NONE", "task_done": False, "stop_requested": False,
        "eye": "physical_right", "eye_order_evidence": "USER_CONFIRMED",
        "crop_xyxy": crop,
        "dds_metadata": capture_metadata, "manual_object_roi": None,
        "classes": ["cardboard box"], "confidence_threshold": 0.3,
        "nms_threshold": 0.7, "imgsz": 1008, "fast": True,
        "checkpoint": str(checkpoint),
        "dart_commit": subprocess.check_output(["git", "-C", str(ROOT / "DART"), "rev-parse", "HEAD"], text=True).strip(),
        "input_sha256": hashlib.sha256((out / "right.png").read_bytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("OUTPUT_DIR=" + str(out), flush=True)
    started = time.perf_counter()
    result = run_multiclass_inference(
        str(out / "right.png"), manifest["classes"], checkpoint_path=str(checkpoint),
        fast=True, warmup=1, output_path=str(out / "annotated.jpg"),
    )
    import numpy as np
    if result.get("masks") is not None:
        np.savez_compressed(out / "masks.npz", masks=result["masks"].detach().cpu().numpy())
    manifest["detections"] = {
        key: result[key].detach().cpu().tolist() if hasattr(result[key], "detach") else result[key]
        for key in ("boxes", "scores", "class_names")
    }
    manifest["elapsed_including_load_warmup_seconds"] = time.perf_counter() - started
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
