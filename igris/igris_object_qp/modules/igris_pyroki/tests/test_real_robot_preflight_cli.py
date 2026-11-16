from __future__ import annotations

from contextlib import redirect_stdout
import io
import sys
import time
import unittest
from unittest import mock

import numpy as np

from igris_pyroki.robot import LowCmdSnapshot, LowStateSnapshot


class FakePassiveTransport:
    def __init__(
        self, *args, emit_samples: bool = True, static_sequence: bool = False, **kwargs
    ) -> None:
        self.emit_samples = emit_samples
        self.static_sequence = static_sequence
        self.closed = False
        self.publisher_constructed = False

    def start(self, on_lowcmd, on_lowstate) -> None:
        if not self.emit_samples:
            return
        base = time.monotonic()
        zeros = np.zeros(31)
        sequences = (0, 0) if self.static_sequence else (10, 11)
        for offset, sequence in zip((0.0, 0.05), sequences, strict=True):
            on_lowcmd(
                LowCmdSnapshot(
                    zeros,
                    zeros,
                    zeros,
                    np.ones(31),
                    np.ones(31),
                    np.ones(5),
                    base + offset,
                    sequence,
                )
            )
            on_lowstate(LowStateSnapshot(zeros, base + offset))

    def start_stream(self, *args, **kwargs) -> None:
        self.publisher_constructed = True
        raise AssertionError("read-only preflight must not start a publisher")

    def close(self) -> None:
        self.closed = True


class RealRobotPreflightCliTest(unittest.TestCase):
    def run_cli(
        self,
        transport: FakePassiveTransport,
        *,
        interrupt: bool = False,
        extra_args: tuple[str, ...] = (),
    ) -> tuple[int, str]:
        from igris_pyroki import cli
        from igris_pyroki.robot import sdk_transport

        output = io.StringIO()
        argv = ["igris-real-preflight", "--duration-s", "0.05", *extra_args]
        sleep_patch = (
            mock.patch.object(cli.time, "sleep", side_effect=KeyboardInterrupt)
            if interrupt
            else mock.patch.object(cli.time, "sleep", wraps=time.sleep)
        )
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(
                sdk_transport,
                "IgrisSdkTransport",
                return_value=transport,
            ),
            sleep_patch,
            redirect_stdout(output),
            self.assertRaises(SystemExit) as exited,
        ):
            cli.real_robot_preflight()
        return int(exited.exception.code), output.getvalue()

    def test_success_path_is_passive_and_closes_transport(self) -> None:
        transport = FakePassiveTransport()

        code, output = self.run_cli(transport)

        self.assertEqual(code, 0, output)
        self.assertIn("PREFLIGHT PASS", output)
        self.assertFalse(transport.publisher_constructed)
        self.assertTrue(transport.closed)

    def test_failure_path_is_passive_and_exits_nonzero(self) -> None:
        transport = FakePassiveTransport(emit_samples=False)

        code, output = self.run_cli(transport)

        self.assertEqual(code, 2)
        self.assertIn("lowcmd_missing", output)
        self.assertFalse(transport.publisher_constructed)
        self.assertTrue(transport.closed)

    def test_interrupted_observation_never_passes(self) -> None:
        transport = FakePassiveTransport()

        code, output = self.run_cli(transport, interrupt=True)

        self.assertEqual(code, 2)
        self.assertIn("observation_interrupted", output)
        self.assertFalse(transport.publisher_constructed)
        self.assertTrue(transport.closed)

    def test_static_sequence_requires_explicit_compatibility_flag(self) -> None:
        without_flag = FakePassiveTransport(static_sequence=True)
        with_flag = FakePassiveTransport(static_sequence=True)

        blocked_code, blocked_output = self.run_cli(without_flag)
        allowed_code, allowed_output = self.run_cli(
            with_flag, extra_args=("--allow-static-sequence",)
        )

        self.assertEqual(blocked_code, 2, blocked_output)
        self.assertIn("lowcmd_sequence_not_progressing", blocked_output)
        self.assertEqual(allowed_code, 0, allowed_output)
        self.assertIn("PREFLIGHT PASS", allowed_output)


if __name__ == "__main__":
    unittest.main()
