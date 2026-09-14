"""One-off, read-only Spark image inference probe; never modifies review labels."""
import argparse
import base64
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/spark_vlm_eval_v1"
MODEL = "Intel/Qwen3.5-122B-A10B-int4-AutoRound"
CASES = ["V03-C02", "V03-C01-detail", "V02-C03-detail", "V01-C03-detail", "V01-C06", "V03-C07-detail", "V03-C01-detail"]
PROMPT = """We label visual approach completion for bimanual box manipulation, NOT grasp/lift/task success. The first three images are head, left wrist, right wrist at the same user-approved reference instant (Video 1, 6.0 seconds). They show a ready state, not a pixel template. The fourth image is the candidate temporal contact sheet: rows head/left/right, columns increasing timestamps printed above each cell.
Judge both hands positioned near opposing sides of the same target box before transport, with temporal approach context. Box height/location/viewpoint may vary. Mere large box pixels or occlusion are insufficient. Distinguish already carrying/placing/withdrawing from a new approach event. Future successful lifting is NOT required. Return UNKNOWN when not supported; do not infer physical contact, depth or safety.
Return exactly one JSON object, no prose or markdown: {"case_id":string,"decision":"READY"|"NOT_YET"|"OTHER_PHASE"|"UNKNOWN","boundary_interval_s":[number,number] or null,"evidence_times_s":[numbers],"reason":string,"limitations":string}. Only cite times shown in the candidate sheet. A boundary interval is an inspection bracket, not dense labels. For OTHER_PHASE use null boundary. No prior scores or verdicts are supplied."""


def run(index):
    sheet = CASES[index]
    case_id = sheet.removesuffix("-detail")
    dest = OUT / f"direct_{index + 1:02d}_{case_id}.json"
    if dest.exists():
        raise RuntimeError(f"Will not overwrite an existing inference result: {dest}")
    paths = [ROOT / f"outputs/reference_{cam}.jpg" for cam in ("head_cam", "left_cam", "right_cam")]
    paths.append(ROOT / f"outputs/candidate_review_v1/{sheet}.jpg")
    content = [{"type": "text", "text": PROMPT + "\ncase_id=" + case_id}]
    images = []
    for path in paths:
        data = path.read_bytes()
        images.append({"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}})
    request = {"model": MODEL, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 900, "chat_template_kwargs": {"enable_thinking": False}}
    encoded = json.dumps(request).encode()
    start = time.perf_counter()
    result = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "Spark", "curl --silent --show-error --fail-with-body --max-time 180 -H 'Content-Type: application/json' --data-binary @- http://172.19.0.3:8000/v1/chat/completions"], input=encoded, capture_output=True, timeout=195)
    wall = time.perf_counter() - start
    record = {"case_id": case_id, "run_index": index + 1, "model_requested": MODEL, "route": "SSH Spark -> existing vLLM image API; NOT text-only spark_delegate MCP", "prompt": PROMPT, "images": images, "image_count": len(images), "request_sha256": hashlib.sha256(encoded).hexdigest(), "settings": {key: value for key, value in request.items() if key != "messages"}, "wall_s": wall, "exit_code": result.returncode, "stderr": result.stderr.decode(errors="replace"), "raw_response": result.stdout.decode(errors="replace")}
    try:
        response = json.loads(record["raw_response"])
        record["response"] = response
        raw = response["choices"][0]["message"]["content"].strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        record["prediction"] = json.loads(raw)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        record["parse_error"] = str(exc)
    OUT.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"path": str(dest), "wall_s": wall, "exit_code": result.returncode, "prediction": record.get("prediction"), "parse_error": record.get("parse_error"), "usage": record.get("response", {}).get("usage")}, ensure_ascii=False), flush=True)
    if result.returncode or "prediction" not in record:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    args = parser.parse_args()
    for index in args.indices:
        if not 0 <= index < len(CASES):
            parser.error("Index outside fixed seven-request protocol")
        run(index)
