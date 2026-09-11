import socket
import threading
import time

from tow3_relay.pyroki_link import PyrokiLink
from tow3_relay.pyroki_protocol import (
    ControlMessage,
    PalmMode,
    StateMessage,
    TargetMessage,
    parse_worker_request,
)


def _server(socket_path):
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)
    return server


def _wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def _state(sequence):
    return StateMessage(
        2,
        sequence,
        float(sequence),
        tuple(float(index) for index in range(31)),
        (1.0, 0.0, 0.0, 0.0),
    )


def _control(sequence):
    return ControlMessage(2, sequence, float(sequence), PalmMode.PALM_FACING, 0.4, 0.0)


def _target(sequence):
    return TargetMessage(
        2, sequence, 2.0, PalmMode.PALM_FACING, 3, 1.0,
        tuple(float(index) for index in range(14)), 0.4, True, "",
    )


def test_unix_link_sends_control_and_reassembles_fragmented_target(unix_socket_path):
    server = _server(unix_socket_path)
    received = []
    target_received = threading.Event()
    target = _target(0)

    def serve():
        connection, _ = server.accept()
        with connection:
            stream = connection.makefile("r", encoding="utf-8")
            received.append(parse_worker_request(stream.readline()))
            payload = target.to_json_line().encode()
            connection.sendall(payload[:11])
            connection.sendall(payload[11:])

    server_thread = threading.Thread(target=serve)
    server_thread.start()
    link = PyrokiLink(unix_socket_path, retry_seconds=0.02, socket_timeout=0.05)
    link.start(lambda value: (received.append(value), target_received.set()))
    try:
        _wait_for(lambda: link.connected)
        control = _control(0)
        link.send_control(control)
        assert target_received.wait(2.0)
        assert received == [control, target]
        server_thread.join(2.0)
        _wait_for(lambda: not link.connected)
    finally:
        link.close()
        link.close()
        server.close()
        server_thread.join(2.0)


def test_unix_link_retries_until_server_appears(unix_socket_path):
    link = PyrokiLink(unix_socket_path, retry_seconds=0.02, socket_timeout=0.02)
    try:
        link.start(lambda _target: None)
        time.sleep(0.05)
        assert not link.connected
        server = _server(unix_socket_path)
        try:
            connection, _ = server.accept()
            with connection:
                _wait_for(lambda: link.connected)
        finally:
            server.close()
    finally:
        link.close()


def test_unix_link_retains_only_latest_state_until_reconnect(unix_socket_path):
    link = PyrokiLink(unix_socket_path, retry_seconds=0.02, socket_timeout=0.02)
    received = []
    server_thread = None
    try:
        link.start(lambda _target: None)
        link.send_state(_state(1))
        link.send_state(_state(2))
        link.send_state(_state(3))
        server = _server(unix_socket_path)

        def serve():
            connection, _ = server.accept()
            with connection:
                received.append(parse_worker_request(connection.makefile("r", encoding="utf-8").readline()))

        server_thread = threading.Thread(target=serve)
        server_thread.start()
        _wait_for(lambda: received)
        assert received == [_state(3)]
    finally:
        link.close()
        if server_thread is not None:
            server_thread.join(2.0)
        if 'server' in locals():
            server.close()


def test_unix_link_preserves_control_order_and_rejects_disconnected_control(unix_socket_path):
    link = PyrokiLink(unix_socket_path, retry_seconds=0.02, socket_timeout=0.02)
    control_one = _control(1)
    control_two = _control(2)
    try:
        link.start(lambda _target: None)
        try:
            link.send_control(control_one)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a disconnected worker accepted a control")

        server = _server(unix_socket_path)
        received = []

        def serve():
            connection, _ = server.accept()
            with connection:
                stream = connection.makefile("r", encoding="utf-8")
                received.extend((
                    parse_worker_request(stream.readline()),
                    parse_worker_request(stream.readline()),
                ))

        server_thread = threading.Thread(target=serve)
        server_thread.start()
        _wait_for(lambda: link.connected)
        link.send_control(control_one)
        link.send_control(control_two)
        _wait_for(lambda: len(received) == 2)
        assert received == [control_one, control_two]
    finally:
        link.close()
        if 'server_thread' in locals():
            server_thread.join(2.0)
        if 'server' in locals():
            server.close()


def test_unix_link_does_not_starve_control_behind_continuous_state(unix_socket_path):
    server = _server(unix_socket_path)
    received = []
    received_control = threading.Event()
    stop_updates = threading.Event()

    def serve():
        connection, _ = server.accept()
        with connection:
            stream = connection.makefile("r", encoding="utf-8")
            while True:
                message = parse_worker_request(stream.readline())
                received.append(message)
                if isinstance(message, ControlMessage):
                    received_control.set()
                    return

    def update_states(link):
        sequence = 10
        while not stop_updates.is_set():
            link.send_state(_state(sequence))
            sequence += 1

    server_thread = threading.Thread(target=serve)
    server_thread.start()
    link = PyrokiLink(unix_socket_path, retry_seconds=0.02, socket_timeout=0.02)
    updater = None
    try:
        link.start(lambda _target: None)
        _wait_for(lambda: link.connected)
        updater = threading.Thread(target=update_states, args=(link,))
        updater.start()
        control = _control(9)
        link.send_control(control)
        assert received_control.wait(2.0)
        assert received[-1] == control
    finally:
        stop_updates.set()
        if updater is not None:
            updater.join(2.0)
        link.close()
        server_thread.join(2.0)
        server.close()


def test_unix_link_pairs_newest_state_with_control_at_enqueue(unix_socket_path):
    server = _server(unix_socket_path)
    link = PyrokiLink(unix_socket_path, retry_seconds=0.02, socket_timeout=0.02)
    state_one = _state(1)
    state_two = _state(2)
    control = _control(3)
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    writer = None
    connection = None
    try:
        client.connect(str(unix_socket_path))
        connection, _ = server.accept()
        with link._condition:
            link._socket = client
        link.send_state(state_one)
        link.send_state(state_two)
        link.send_control(control)

        with link._condition:
            assert link._controls[0] == (state_two, control)
            assert link._pending_state is None

        writer = threading.Thread(target=link._writer_loop)
        writer.start()
        stream = connection.makefile("r", encoding="utf-8")
        received = [
            parse_worker_request(stream.readline()),
            parse_worker_request(stream.readline()),
        ]
        assert received == [state_two, control]
    finally:
        link.close()
        if writer is not None:
            writer.join(2.0)
        if connection is not None:
            connection.close()
        server.close()
