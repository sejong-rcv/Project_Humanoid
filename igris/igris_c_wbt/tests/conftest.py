"""sim 비의존 테스트. 실행: ~/IsaacLab/isaaclab.sh -p -m pytest tests -q"""
import sys
from pathlib import Path

EXT = Path(__file__).resolve().parents[1]
if str(EXT) not in sys.path:
    sys.path.insert(0, str(EXT))
