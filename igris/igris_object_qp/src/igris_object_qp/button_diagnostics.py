"""Best-effort, nonblocking JSONL diagnostics for physical operator buttons."""
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time


class ButtonDiagnostics:
    """A bounded event sink whose callers never perform filesystem I/O."""

    def __init__(self, directory, *, capacity=256):
        directory=Path(directory)
        self.path=directory/f'tow3_buttons_{time.time_ns()}_{os.getpid()}_{id(self):x}.jsonl'
        self.queue=Queue(maxsize=capacity)
        self.dropped=0;self.errors=0;self.last_error=''
        self.last_reason='starting';self.last_event='--'
        self._stop=threading.Event()
        self._thread=None
        try:
            self._thread=threading.Thread(target=self._write,name='tow3-button-diagnostics',daemon=True)
            self._thread.start()
        except Exception as exc:
            self.errors+=1;self.last_error=str(exc)

    def record(self, event, **fields):
        """Enqueue one record without waiting; diagnostic failure is invisible upstream."""
        record=dict(event=event,logged_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),**fields)
        self.last_event=event
        self.last_reason=str(fields.get('reason',fields.get('result',event)))
        try:self.queue.put_nowait(record)
        except Full:self.dropped+=1
        except Exception as exc:
            self.errors+=1;self.last_error=str(exc)

    def snapshot(self):
        return dict(path=str(self.path),event=self.last_event,reason=self.last_reason,
                    dropped=self.dropped,errors=self.errors,error=self.last_error)

    def _write(self):
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            with self.path.open('x',encoding='utf-8') as stream:
                while not self._stop.is_set() or not self.queue.empty():
                    try:record=self.queue.get(timeout=.05)
                    except Empty:continue
                    try:
                        stream.write(json.dumps(record,separators=(',',':'),default=str)+'\n')
                        stream.flush()
                    except Exception as exc:
                        self.errors+=1;self.last_error=str(exc)
        except Exception as exc:
            self.errors+=1;self.last_error=str(exc)

    def close(self, timeout=.5):
        self._stop.set()
        try:
            if self._thread is not None:self._thread.join(timeout=max(0.,timeout))
        except Exception as exc:
            self.errors+=1;self.last_error=str(exc)
