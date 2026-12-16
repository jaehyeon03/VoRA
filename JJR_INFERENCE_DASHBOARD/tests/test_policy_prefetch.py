import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_prefetch import PolicyPrefetcher, align_prediction, prefetch_offset


class PredictionAlignmentTests(unittest.TestCase):
    def test_mid_chunk_prediction_aligns_with_next_eight_commands(self):
        current = list(range(16))
        lead = prefetch_offset(8, len(current))
        self.assertEqual(lead, 4)
        # The new observation is taken after step 3. Four more actions run
        # before the new chunk starts, so its first four predictions are stale.
        next_prediction = list(range(4, 20))
        aligned = align_prediction(next_prediction, lead, 8)
        self.assertEqual(aligned[:8], list(range(8, 16)))
        self.assertEqual(aligned[8:], list(range(16, 20)))
        self.assertEqual(current[8:16], aligned[:8])

    def test_short_predictions_never_access_future_steps(self):
        self.assertEqual(prefetch_offset(16, 16), 0)
        with self.assertRaises(ValueError):
            prefetch_offset(8, 7)
        with self.assertRaises(ValueError):
            align_prediction(list(range(10)), 4, 8)


class FakeClient:
    def __init__(self, delay):
        self.delay = delay
        self.closed = threading.Event()

    def get_action(self, observation):
        time.sleep(self.delay)
        return {"action": observation}

    def close(self):
        self.closed.set()


class PolicyPrefetcherTests(unittest.TestCase):
    def test_query_finishes_while_motor_thread_continues(self):
        client = FakeClient(0.04)
        prefetcher = PolicyPrefetcher(lambda: client)
        try:
            future = prefetcher.submit("next chunk")
            time.sleep(0.06)
            self.assertTrue(future.done())
            result, latency = prefetcher.wait(future, threading.Event())
            self.assertEqual(result, {"action": "next chunk"})
            self.assertGreaterEqual(latency, 0.04)
        finally:
            prefetcher.close()
        self.assertTrue(client.closed.wait(1))

    def test_stop_interrupts_policy_wait(self):
        client = FakeClient(0.3)
        prefetcher = PolicyPrefetcher(lambda: client)
        stop = threading.Event()
        try:
            future = prefetcher.submit("next chunk")
            threading.Timer(0.03, stop.set).start()
            started = time.perf_counter()
            with self.assertRaises(InterruptedError):
                prefetcher.wait(future, stop)
            self.assertLess(time.perf_counter() - started, 0.2)
        finally:
            prefetcher.close()
        self.assertTrue(client.closed.wait(1))


if __name__ == "__main__":
    unittest.main()
