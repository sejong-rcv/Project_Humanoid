"""Apply the reviewed patch to open-gopro 0.19.8 in this Python environment."""

import importlib.metadata
import importlib.util
import shutil
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    if importlib.metadata.version("open-gopro") != "0.19.8":
        raise RuntimeError("This patch is verified only for open-gopro 0.19.8.")
    spec = importlib.util.find_spec("open_gopro")
    target = Path(spec.origin).parent / "demos/gui/util.py"
    patch = Path(__file__).with_name("open-gopro-0.19.8-low-latency.patch")
    with tempfile.TemporaryDirectory(prefix="gopro-patch-") as temporary:
        candidate = Path(temporary) / "open_gopro/demos/gui/util.py"
        candidate.parent.mkdir(parents=True)
        # The published wheel uses CRLF. Normalize only the temporary candidate.
        candidate.write_text(target.read_text())
        command = ["git", "apply", str(patch)]
        reverse = subprocess.run(command + ["--reverse", "--check"], cwd=temporary, capture_output=True)
        if reverse.returncode == 0:
            print(f"Already applied: {target}")
            return
        subprocess.run(command + ["--check"], cwd=temporary, check=True)
        subprocess.run(command, cwd=temporary, check=True)
        backup = target.with_suffix(".py.pre-low-latency.bak")
        if backup.exists():
            raise RuntimeError(f"Backup already exists; inspect it before applying: {backup}")
        shutil.copy2(target, backup)
        target.write_text(candidate.read_text())
        print(f"Applied: {target}\nOriginal backup: {backup}")


if __name__ == "__main__":
    main()
