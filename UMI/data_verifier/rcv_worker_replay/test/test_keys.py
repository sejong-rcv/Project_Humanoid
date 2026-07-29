from rcv_worker_replay.keys import parse_keys


def test_arrows_enter_quit():
    assert parse_keys(b"\x1b[C") == ["next"]
    assert parse_keys(b"\x1b[D") == ["prev"]
    assert parse_keys(b"\r \n") == ["replay", "replay", "replay"]
    assert parse_keys(b"qQ") == ["quit", "quit"]
    assert parse_keys(b"\x1b[A\x1b[") == []
