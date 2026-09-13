#!/usr/bin/env python3
"""Record native TOW3 MasterArmState; WebSocket right B toggles episodes."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'igris_core'))
from igris_core.tow3_dds_cli import main

if __name__ == '__main__':
    argv = sys.argv[1:]
    if '--output' not in argv and not any(x.startswith('--output=') for x in argv):
        argv = ['--output', str(ROOT/'artifacts/tow3_recordings'), *argv]
    raise SystemExit(main(argv))
