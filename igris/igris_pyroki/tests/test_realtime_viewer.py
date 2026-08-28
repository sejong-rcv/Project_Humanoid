from __future__ import annotations

from threading import Event
import time
import unittest


class RealtimeViewerWorkerTest(unittest.TestCase):
    def test_slow_renderer_keeps_only_latest_pending_value(self) -> None:
        from igris_pyroki.gui.realtime_benchmark import _LatestRenderWorker

        started = Event()
        release = Event()
        rendered: list[int] = []

        def render(value: int) -> None:
            rendered.append(value)
            if value == 1:
                started.set()
                self.assertTrue(release.wait(timeout=1.0))

        worker = _LatestRenderWorker(render, max_hz=1000.0)
        worker.submit(1)
        self.assertTrue(started.wait(timeout=1.0))
        worker.submit(2)
        worker.submit(3)
        release.set()
        worker.close()

        self.assertEqual(rendered, [1, 3])

    def test_frequent_submissions_do_not_bypass_render_rate_limit(self) -> None:
        from igris_pyroki.gui.realtime_benchmark import _LatestRenderWorker

        first = Event()
        second = Event()
        rendered: list[int] = []
        timestamps: list[float] = []

        def render(value: int) -> None:
            rendered.append(value)
            timestamps.append(time.monotonic())
            (first if len(rendered) == 1 else second).set()

        worker = _LatestRenderWorker(render, max_hz=20.0)
        worker.submit(1)
        self.assertTrue(first.wait(timeout=1.0))
        worker.submit(2)
        time.sleep(0.01)
        worker.submit(3)
        time.sleep(0.01)
        worker.submit(4)
        self.assertTrue(second.wait(timeout=1.0))
        worker.close()

        self.assertGreaterEqual(timestamps[1] - timestamps[0], 0.04)
        self.assertEqual(rendered[1], 4)


if __name__ == "__main__":
    unittest.main()
