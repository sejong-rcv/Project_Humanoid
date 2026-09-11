"""Launch the standalone DDS-free hand and head target and ghost viewer."""

import time

from igris_ik import UpperBodyIK
from igris_ik.gui import BimanualIKViewer


def main() -> None:
    ik = UpperBodyIK()
    ik.warmup(ik.default_configuration())
    viewer = BimanualIKViewer(ik, ik.default_configuration(), port=8080)
    print("Viser GUI: http://localhost:8080")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
