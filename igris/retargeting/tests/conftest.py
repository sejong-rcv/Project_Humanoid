"""tools/ 를 import 경로에 올린다 (도구는 패키지가 아니라 스크립트다)."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
