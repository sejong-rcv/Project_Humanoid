"""Local mailbox peer only; no DDS, robot transport, or Viser processes."""

import fcntl
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from lerobot.robots.igris_c.record_handoff import KIND, ViserTowHandoff, discover, read_packet, write_packet


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.directory = self.root / "viser"
        self.directory.mkdir()
        self.state = dict(
            kind=KIND,
            pid=os.getpid(),
            token="test-server",
            phase="idle",
            eligible=True,
            persistent_motion=True,
            active=True,
            lease=None,
            reply=None,
        )
        self.commands = []
        self.halt = threading.Event()
        self.peer_fault = None
        self.reject = False
        self.publish()

    def publish(self):
        write_packet(self.directory / "status.json", {**self.state, "at": time.monotonic()})

    def start_peer(self):
        def run():
            seen = set()
            try:
                while not self.halt.is_set():
                    command = read_packet(self.directory / "command.json")
                    if command and command["id"] not in seen:
                        seen.add(command["id"])
                        self.commands.append(command)
                        phase = (
                            "error"
                            if self.reject or command["action"] == "abort"
                            else ("enabled" if command["auto_resume"] else "wait_c")
                        )
                        self.state.update(
                            phase=phase,
                            lease=None,
                            reply=dict(
                                id=command["id"],
                                lease=command["lease"],
                                phase=phase,
                                ok=phase != "error",
                                error="peer rejected",
                            ),
                        )
                    self.publish()
                    self.halt.wait(0.005)
            except BaseException as exc:
                self.peer_fault = exc

        peer = threading.Thread(target=run, daemon=True)
        peer.start()

        def close():
            self.halt.set()
            peer.join(2)
            self.assertFalse(peer.is_alive())
            self.assertIsNone(self.peer_fault)

        self.addCleanup(close)

    def client(self, *, auto_resume=False):
        return ViserTowHandoff(
            self.root, self.root / "logs", threading.Event(), Mock(), auto_resume=auto_resume
        )

    def test_request_keeps_sender_alive_and_never_sends_suspend_resume(self):
        self.start_peer()
        for automatic in (False, True):
            client = self.client(auto_resume=automatic)
            with client:
                self.assertTrue(client.state["active"])
                client.execute({"targets": "fake worker handles this"})
            self.assertTrue(client.state["active"])
            self.assertEqual(client.state["phase"], "enabled" if automatic else "wait_c")
            self.assertFalse(client.thread.is_alive())
            request = self.commands[-1]
            client.update.assert_any_call(
                phase_handoff={
                    "directory": str(self.directory),
                    "id": request["id"],
                    "lease": request["lease"],
                }
            )
        self.assertEqual([c["action"] for c in self.commands], ["motion", "motion"])
        self.assertTrue(all(c["motion"] == {"targets": "fake worker handles this"} for c in self.commands))

    def test_old_viser_rejected_without_sending(self):
        self.state["kind"] = "igris-record-handoff-v1"
        self.publish()
        with self.assertRaisesRegex(RuntimeError, "업데이트한 Viser"), self.client():
            pass
        self.assertFalse((self.directory / "command.json").exists())

    def test_rejected_motion_aborts_without_auto_enable(self):
        self.reject = True
        self.start_peer()
        client = self.client(auto_resume=True)
        with self.assertRaisesRegex(RuntimeError, "peer rejected"), client:
            client.execute({})
        self.assertEqual(read_packet(self.directory / "command.json")["action"], "abort")

    def test_user_stop_aborts_pending_motion(self):
        client = self.client()
        with self.assertRaises(InterruptedError), client:
            client.sent = True
            client.stopped.set()
            client.execute({})
        self.assertEqual(read_packet(self.directory / "command.json")["action"], "abort")

    def test_stale_restarted_or_dead_viser_fails(self):
        for failure in ("stale", "token", "active", "closed"):
            with self.subTest(failure=failure):
                client = self.client()
                client.directory = self.directory
                client.token = self.state["token"]
                state = {**self.state, "at": time.monotonic()}
                if failure == "stale":
                    state["at"] -= 3
                elif failure == "token":
                    state["token"] = "restarted"
                elif failure == "active":
                    state["active"] = False
                else:
                    state["phase"] = "closed"
                write_packet(self.directory / "status.json", state)
                with self.assertRaises(RuntimeError):
                    client.check()

    def test_ambiguous_stale_and_client_lock_conflicts_do_not_send(self):
        with (self.directory / "client.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, "다른 Record Studio"), self.client():
                pass
            self.assertFalse((self.directory / "command.json").exists())
        duplicate = self.root / "second"
        duplicate.mkdir()
        write_packet(duplicate / "status.json", read_packet(self.directory / "status.json"))
        with self.assertRaisesRegex(RuntimeError, "2개"):
            discover(self.root)
        for folder in (self.directory, duplicate):
            write_packet(folder / "status.json", {**self.state, "at": time.monotonic() - 3})
        with self.assertRaisesRegex(RuntimeError, "0개"):
            discover(self.root)


if __name__ == "__main__":
    unittest.main()
