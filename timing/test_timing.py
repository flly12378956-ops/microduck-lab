import unittest
from jetson_queue import Executor, Frame, PERIOD, BUS, TARGET, WATCHDOG, LEASE
from experiment import simulate

ORIGIN = 9_000_007
SESSION = 123


class TestExecutor(unittest.TestCase):
    def setUp(self):
        self.q = Executor(SESSION, ORIGIN, 3)
        self.frame = Frame(SESSION, 0, ORIGIN)
        self.due = ORIGIN + TARGET - BUS

    def start(self):
        self.assertTrue(self.q.receive(ORIGIN, self.frame))
        self.assertEqual(self.q.poll(self.due), self.frame)

    def test_valid_schedule_boundary(self):
        for i in range(3):
            now = self.due + i * PERIOD
            f = Frame(SESSION, i, ORIGIN + i * PERIOD)
            self.assertIsNone(self.q.poll(now - 1))
            self.assertTrue(self.q.receive(now, f))
            self.assertEqual(self.q.poll(now), f)
            self.assertIsNone(self.q.poll(now))
            self.assertTrue(self.q.acknowledge(now + BUS, SESSION, i))
        self.assertTrue(self.q.finished)
        self.assertFalse(self.q.receive(self.due + 10 * PERIOD, self.frame))
        self.assertIsNone(self.q.reason)

    def test_reordered(self):
        for i in [2, 1, 0]:
            self.assertTrue(self.q.receive(self.due, Frame(SESSION, i, ORIGIN + i * PERIOD)))
        self.assertEqual(self.q.reordered, 2)
        self.assertEqual(self.q.poll(self.due), self.frame)
        self.assertTrue(self.q.acknowledge(self.due + BUS, SESSION, 0))
        self.assertEqual(self.q.poll(self.due + PERIOD).seq, 1)

    def test_drop_malformed_replay_future(self):
        for f in (
            False,
            None,
            Frame(SESSION, False, ORIGIN),
            Frame(SESSION, 1, ORIGIN + PERIOD),
            Frame(SESSION + 1, 0, ORIGIN),
            Frame(SESSION, 10, ORIGIN),
            Frame(SESSION, 0, ORIGIN + 1),
        ):
            self.assertFalse(self.q.receive(ORIGIN, f))
        self.assertTrue(self.q.receive(ORIGIN, self.frame))
        self.assertFalse(self.q.receive(ORIGIN + 1, self.frame))
        self.assertEqual(self.q.poll(self.due), self.frame)
        self.assertFalse(self.q.receive(self.due + 1, self.frame))
        self.assertEqual(self.q.drops["stale"], 1)

    def test_previous_session_cannot_unlatch(self):
        self.q.poll(self.due)
        self.assertEqual(self.q.reason, "missing_slot")
        self.assertFalse(self.q.receive(self.due, self.frame))
        self.assertFalse(self.q.heartbeat(self.due + 5, SESSION, self.due + 5))
        self.assertIsNone(self.q.poll(self.due + PERIOD))
        new = Executor(SESSION + 1, self.due + PERIOD, 3)
        self.assertFalse(new.receive(new.time, self.frame))

    def test_silent_bus(self):
        self.start()
        self.assertFalse(self.q.acknowledge(self.due + 500, SESSION + 1, 0))
        self.assertFalse(self.q.acknowledge(self.due + 1500, SESSION, 1))
        self.assertIsNone(self.q.poll(self.due + WATCHDOG))
        self.assertEqual(self.q.reason, "bus_timeout")
        self.assertFalse(self.q.acknowledge(self.due + WATCHDOG + 1, SESSION, 0))
        self.assertIsNotNone(self.q.pending)

    def test_late_response(self):
        self.start()
        self.assertFalse(self.q.acknowledge(self.due + BUS + 1, SESSION, 0))
        self.assertEqual(self.q.reason, "late_bus")

    def test_wakeup_late(self):
        self.assertTrue(self.q.receive(ORIGIN, self.frame))
        self.assertIsNone(self.q.poll(self.due + 1))
        self.assertEqual(self.q.reason, "missed_wakeup")

    def test_clock_rollback(self):
        self.assertTrue(self.q.receive(ORIGIN, self.frame))
        self.assertIsNone(self.q.poll(ORIGIN - 1))
        self.assertEqual(self.q.reason, "clock_error")

    def test_lease_expiry(self):
        q = Executor(SESSION, ORIGIN, 30)
        for i in range(5):
            t = ORIGIN + TARGET - BUS + i * PERIOD
            self.assertTrue(q.receive(t, Frame(SESSION, i, ORIGIN + i * PERIOD)))
            self.assertEqual(q.poll(t).seq, i)
            self.assertTrue(q.acknowledge(t + 1000, SESSION, i))
        self.assertFalse(q.heartbeat(ORIGIN + LEASE - 1, SESSION, ORIGIN))
        self.assertFalse(q.heartbeat(ORIGIN + LEASE, SESSION, ORIGIN + LEASE))
        self.assertEqual(q.reason, "lease_expired")

    def test_primary_cases(self):
        for case in ("nominal", "loss", "disconnect", "lease", "bus_timeout", "late", "mixed"):
            with self.subTest(case=case):
                a, _ = simulate(case, 2600)
                b, _ = simulate(case, 2600)
                self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
