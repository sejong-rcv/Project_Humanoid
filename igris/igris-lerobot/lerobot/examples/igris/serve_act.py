"""Keep ACT resident on the GPU; no cameras, DDS participant or robot commands."""

import argparse
import signal
from contextlib import suppress
from pathlib import Path

import yaml

from lerobot.robots.igris_c.act_server import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", "--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config_path.read_text())
    if not isinstance(cfg, dict) or not cfg.get("inference_server"):
        parser.error("YAML requires inference_server: /private/directory/inference.sock")

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    with suppress(KeyboardInterrupt):
        serve(cfg)


if __name__ == "__main__":
    main()
