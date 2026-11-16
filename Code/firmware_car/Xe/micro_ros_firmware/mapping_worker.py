"""Bound mapping latency: one active frame and only the newest pending frame."""
import threading
import time


class LatestFrameWorker:
    def __init__(self, consume, interval=.25):
        self.consume = consume
        self.interval = interval
        self.condition = threading.Condition()
        self.pending = None
        self.closed = False
        self.thread = threading.Thread(target=self._run, name='map-worker', daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, frame):
        with self.condition:
            if not self.closed:
                self.pending = frame
                self.condition.notify()

    def _run(self):
        next_start = 0.
        while True:
            with self.condition:
                while not self.closed:
                    delay = max(0., next_start - time.monotonic())
                    if self.pending is not None and delay == 0:
                        break
                    self.condition.wait(delay if self.pending is not None else None)
                if self.closed:
                    return
                frame, self.pending = self.pending, None
            next_start = time.monotonic() + self.interval
            self.consume(frame)

    def stop(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify_all()
        self.thread.join(timeout=2)
