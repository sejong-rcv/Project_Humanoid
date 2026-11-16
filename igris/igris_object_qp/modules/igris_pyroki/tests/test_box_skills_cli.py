import sys

import pytest


@pytest.mark.parametrize("viewer_fails", [False, True])
def test_sdk_cli_is_read_only_and_closes_monitor(monkeypatch, viewer_fails):
    from igris_pyroki import BimanualIK, cli
    from igris_pyroki.gui import box_skills
    from igris_pyroki.robot import sdk_transport

    transports = []

    class Transport:
        def __init__(self, domain_id, namespace, **kwargs):
            self.started = self.closed = False
            self.domain_id, self.namespace = domain_id, namespace
            transports.append(self)

        def start(self, on_lowcmd, on_lowstate):
            self.started = True

        def start_stream(self, *args, **kwargs):
            pytest.fail("read-only viewer attempted command streaming")

        def close(self):
            self.closed = True

    class Viewer:
        url = "http://localhost:8093"

        def __init__(self, *args, monitor=None, **kwargs):
            assert monitor is not None and monitor.transport.started
            if viewer_fails:
                raise RuntimeError("viewer startup failure")

        def update_once(self):
            raise KeyboardInterrupt

        def close(self):
            pass

    monkeypatch.setattr(sys, "argv", ["box-skills", "--robot-source", "sdk", "--no-browser"])
    monkeypatch.setattr(sdk_transport, "IgrisSdkTransport", Transport)
    monkeypatch.setattr(box_skills, "BoxSkillsViewer", Viewer)
    monkeypatch.setattr(BimanualIK, "warmup", lambda *args: None)
    if viewer_fails:
        with pytest.raises(RuntimeError, match="viewer startup failure"):
            cli.box_skills_viser()
    else:
        cli.box_skills_viser()
    assert len(transports) == 1
    assert transports[0].started and transports[0].closed
    assert transports[0].namespace == "igris_c_IG17"


def test_help_does_not_import_native_sdk(monkeypatch, capsys):
    from igris_pyroki import cli
    monkeypatch.setattr(sys, "argv", ["box-skills", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.box_skills_viser()
    assert exc.value.code == 0
    assert "--robot-source" in capsys.readouterr().out
    assert "igris_c_sdk" not in sys.modules
