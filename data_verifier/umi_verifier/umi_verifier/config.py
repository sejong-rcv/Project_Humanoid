"""config 로딩 + 이식성 경로 해소.

로봇 asset 경로(robot_usd/robot_urdf)를 절대경로로 박지 않고, repo 루트 기준
상대경로로 두고 로드 시점에 해소한다. repo 루트는 `RCV_ROOT` 환경변수 → 없으면
이 파일 위치에서 자동 추정(Project_Humanoid). 다른 머신에서 clone 해도 동작한다.
"""
import os
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "default.yaml"


def repo_root() -> Path:
    """Project_Humanoid 루트. RCV_ROOT env 우선, 없으면 이 파일 기준 자동 추정.

    config.py = <root>/data_verifier/umi_verifier/umi_verifier/config.py → parents[3] = <root>.
    """
    env = os.environ.get("RCV_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


def resolve_path(p) -> str:
    """절대경로면 그대로, 상대경로면 repo 루트 기준으로 해소해 문자열 반환."""
    q = Path(p)
    return str(q if q.is_absolute() else (repo_root() / q))


def load_config(path=None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    with open(p) as f:
        cfg = yaml.safe_load(f)
    # 로봇 asset 경로를 repo 루트 기준으로 해소(상대경로 config 를 다른 머신에서도 로드 가능하게).
    sc = cfg.get("scene", {})
    for key in ("robot_usd", "robot_urdf"):
        if sc.get(key):
            sc[key] = resolve_path(sc[key])
    return cfg
