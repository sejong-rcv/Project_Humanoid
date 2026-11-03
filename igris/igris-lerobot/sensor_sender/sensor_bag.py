"""Bounded background MCAP writer. Disk failures abort instead of hiding loss."""

from pathlib import Path
import queue
import threading


class BagWriter:
    def __init__(self, path, topics, max_bytes=64 * 1024 * 1024):
        import rosbag2_py
        self.path = Path(path)
        self.topics = frozenset(topics)
        if self.path.exists():
            raise FileExistsError(f"Refusing to overwrite bag: {path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = rosbag2_py.SequentialWriter()
        self.writer.open(rosbag2_py.StorageOptions(uri=str(self.path), storage_id="mcap"),
                         rosbag2_py.ConverterOptions("cdr", "cdr"))
        for index, (topic, message_type) in enumerate(topics.items()):
            self.writer.create_topic(rosbag2_py.TopicMetadata(
                id=index, name=topic, type=message_type, serialization_format="cdr"))
        self.queue = queue.Queue(maxsize=512)
        self.max_bytes, self.queued_bytes = max_bytes, 0
        self.lock = threading.Lock()
        self.error = None
        self.written = 0
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="mcap-writer", daemon=True)
        self.thread.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"MCAP recording failed: {self.error}") from self.error

    def accepts(self, topic):
        return topic in self.topics

    def submit(self, topic, data, stamp):
        self.check()
        with self.lock:
            if self.closed:
                raise RuntimeError("Bag writer is closed")
            if self.queued_bytes + len(data) > self.max_bytes:
                raise BufferError("MCAP disk cannot keep up: byte queue full")
            self.queued_bytes += len(data)
            try:
                self.queue.put_nowait((topic, data, stamp))
            except queue.Full:
                self.queued_bytes -= len(data)
                raise BufferError("MCAP disk cannot keep up: message queue full") from None

    def _run(self):
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    break
                topic, data, stamp = item
                self.writer.write(topic, data, stamp)
                self.written += 1
                with self.lock:
                    self.queued_bytes -= len(data)
        except Exception as exc:
            self.error = exc
        finally:
            try:
                self.writer.close()
            except Exception as exc:
                self.error = self.error or exc

    def close(self):
        with self.lock:
            if self.closed:
                self.check()
                return
            self.closed = True
        # Drain every accepted record before closing metadata. Check for failed
        # workers while waiting so a full queue cannot deadlock shutdown.
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=0.1)
                break
            except queue.Full:
                self.check()
        self.thread.join(timeout=20)
        if self.thread.is_alive():
            raise TimeoutError("MCAP writer did not finish within 20 seconds")
        self.check()
