"""Per-client, single-use confirmation for explicit WALK_LOW activation."""
import threading
import uuid


class WalkLowConfirmation:
    """Own client-local modals without granting command authority to a callback."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending = {}

    @staticmethod
    def _close(modal):
        try:
            if not getattr(modal, 'closed', False):
                modal.close()
        except Exception:
            # A disconnected browser has already discarded its local GUI.
            pass

    def _cancel(self, client_id, token):
        with self._lock:
            pending = self._pending.get(client_id)
            if pending is None or pending[0] != token:
                return None
            self._pending.pop(client_id, None)
            return pending[1]

    def request(self, event, enqueue):
        """Open a modal only for the browser that produced a real GUI event."""
        client = getattr(event, 'client', None)
        client_id = getattr(event, 'client_id', None)
        if (client is None or client_id is None
                or getattr(client, 'client_id', None) != client_id):
            return False

        token = uuid.uuid4().hex
        modal = client.gui.add_modal('WALK_LOW 전환 확인')
        with modal:
            client.gui.add_markdown(
                '**제조사 보행 정책을 활성화합니다.**  '
                'TOW3 연결은 전환 완료 후 별도 단계입니다.\n\n'
                '로봇이 물리적으로 바닥에 지지되어 있고, HOME 및 Walk Standby가 '
                '완료되었으며 주변 장애물이 없는지 다시 확인하세요.'
            )
            cancel = client.gui.add_button('취소')
            execute = client.gui.add_button('실행')

        with self._lock:
            old = self._pending.pop(client_id, None)
            self._pending[client_id] = (token, modal, False)
        if old is not None:
            self._close(old[1])

        def cancel_once(button_event):
            if (getattr(button_event, 'client_id', None) != client_id
                    or getattr(button_event, 'client', None) is not client):
                return
            current = self._cancel(client_id, token)
            if current is not None:
                self._close(current)

        def execute_once(button_event):
            if (getattr(button_event, 'client_id', None) != client_id
                    or getattr(button_event, 'client', None) is not client):
                return
            with self._lock:
                pending = self._pending.get(client_id)
                if pending is None or pending[0] != token:
                    return
                if pending[2]:
                    # The first click already queued this authorization.
                    # A duplicate callback must not revoke it before dispatch.
                    return
                if getattr(pending[1], 'closed', False):
                    self._pending.pop(client_id, None)
                    return
                modal = pending[1]
                self._pending[client_id] = (token, modal, True)
            self._close(modal)
            enqueue(dict(command='activate_walk_low',client_id=client_id,
                         confirmation=token))

        cancel.on_click(cancel_once)
        execute.on_click(execute_once)
        return True

    def consume(self, request):
        """Consume one confirmed, still-authorized request at queue dispatch."""
        if not isinstance(request, dict) or request.get('command') != 'activate_walk_low':
            return False
        client_id = request.get('client_id')
        token = request.get('confirmation')
        if not isinstance(client_id, int) or not isinstance(token, str):
            return False
        with self._lock:
            pending = self._pending.get(client_id)
            if pending is None or pending[0] != token or pending[2] is not True:
                return False
            self._pending.pop(client_id, None)
            return True

    def disconnect(self, client):
        client_id = getattr(client, 'client_id', client)
        with self._lock:
            pending = self._pending.pop(client_id, None)
        if pending is not None:
            self._close(pending[1])

    def close(self):
        with self._lock:
            pending = tuple(self._pending.values())
            self._pending.clear()
        for _, modal, _ in pending:
            self._close(modal)
