"""Launch the standalone DDS-free bimanual target and ghost viewer."""

import time

from igris_pyroki import BimanualIK
from igris_pyroki.gui import BimanualIKViewer


def main() -> None:
    ik = BimanualIK()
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
