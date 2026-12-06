import threading
import unittest

from mapping_worker import LatestFrameWorker


class WorkerTests(unittest.TestCase):
    def test_slow_mapping_never_blocks_input_and_skips_old_pending_frames(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        received = []
        def consume(frame):
            received.append(frame)
            if frame == 1:
                entered.set()
                release.wait(2)
            if frame == 100:
                finished.set()
        worker = LatestFrameWorker(consume, interval=0)
        worker.start()
        try:
            worker.submit(1)
            self.assertTrue(entered.wait(1))
            for frame in range(2, 101):
                worker.submit(frame)
            release.set()
            self.assertTrue(finished.wait(2))
            self.assertEqual(received, [1, 100])
        finally:
            release.set()
            worker.stop()
