from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
for source in (
    ROOT / "third_party" / "igris_core",
    ROOT / "third_party" / "igris_pyroki" / "src",
):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
