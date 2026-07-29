import json
from pathlib import Path
import numpy as np

def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x

class ReportWriter:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        (self.out / "episodes").mkdir(parents=True, exist_ok=True)

    def _ep_path(self, episode_id: str) -> Path:
        return self.out / "episodes" / f"{episode_id}.json"

    def has_episode(self, episode_id: str) -> bool:
        return self._ep_path(episode_id).exists()

    def write_episode(self, verdict, timeseries=None) -> Path:
        p = self._ep_path(verdict.episode_id)
        p.write_text(json.dumps(_jsonable(
            {"verdict": verdict.to_dict(), "timeseries": timeseries or {}}), indent=1))
        return p

    def write_summary(self) -> Path:
        eps, hist, passed = [], {}, 0
        for f in sorted((self.out / "episodes").glob("*.json")):
            v = json.loads(f.read_text())["verdict"]
            eps.append({"episode_id": v["episode_id"], "passed": v["passed"],
                        "fail_codes": v["fail_codes"]})
            passed += int(v["passed"])
            for c in v["fail_codes"]:
                hist[c] = hist.get(c, 0) + 1
        p = self.out / "summary.json"
        p.write_text(json.dumps({"total": len(eps), "passed": passed,
                                 "pass_rate": passed / max(len(eps), 1),
                                 "fail_code_histogram": hist, "episodes": eps}, indent=1))
        return p
