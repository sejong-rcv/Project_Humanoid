from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
EXT_ROOT = PKG_ROOT.parent                       # igris/igris_c_wbt
REPO_ROOT = EXT_ROOT.parents[1]                  # Project_Humanoid
EXPORT_DIR = EXT_ROOT / "exports"
LOG_ROOT = EXT_ROOT / "logs" / "rsl_rl"
