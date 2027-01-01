import unittest
from dataclasses import replace
from timing.p0_clock import Sample, Latched, MS
from timing import p0_replay as r


def packets(n):
    for i in range(2 * n):
        t = i * 5 * MS
        yield Sample(i, t, t + MS, t + 2 * MS, t + 3 * MS, (0.0, 0.0, 0.0))


class Timing(unittest.TestCase):
    def test_absolute_anchor_does_not_remove_sender_wakeup(self):
        rows = list(r.replay(packets(4), [2 * MS, MS, 3 * MS, MS], [0, 0, MS, 0]))
        self.assertEqual(
            [v.host_send for v in rows], [2 * MS, 12 * MS, 23 * MS, 32 * MS]
        )
        self.assertEqual(
            [v.direct_send for v in rows], [2 * MS, 11 * MS, 24 * MS, 31 * MS]
        )
        self.assertEqual([v.chosen_sample for v in rows], [None, 1, 3, 5])
        self.assertEqual(rows[2].prepared_by, 0)
        self.assertIsNone(rows[1].reply_received)
        self.assertIsNone(rows[1].position_feedback)
        self.assertEqual(rows[1].published, 8 * MS)
        self.assertEqual(rows[1].samples, 2)

    def test_publication_boundary_moves_use_by_one_slot(self):
        packet = list(packets(4))
        packet[1] = replace(packet[1], published=10 * MS)
        a = list(r.replay(packet, [MS] * 4, [0] * 4))
        packet[1] = replace(packet[1], published=10 * MS + 1)
        b = list(r.replay(packet, [MS] * 4, [0] * 4))
        self.assertEqual(a[1].chosen_sample, 1)
        self.assertEqual(b[1].chosen_sample, 0)
        self.assertEqual(b[2].samples, 3)
        self.assertEqual(sum(v.samples for v in b), 6)

    def test_last_sample_missing_or_ghost_is_rejected(self):
        for n in (3, 5):
            with self.assertRaises(ValueError):
                list(r.replay(packets(n), [MS] * 4, [0] * 4))

    def test_late_processing_and_late_wakeup_are_not_rescheduled(self):
        for work, late in ((10, 0), (1, 9)):
            log = []
            with self.assertRaises(Latched):
                for row in r.replay(packets(3), [MS, work * MS, MS], [0, late * MS, 0]):
                    log.append(row)
            self.assertEqual(len(log), 1)

    def test_no_future_planning_estimate_or_future_gyro_affects_earlier_slots(self):
        a = list(r.replay(packets(5), [MS] * 5, [0] * 5))
        f = list(packets(5))
        f[7] = replace(f[7], published=40 * MS, gyro=(1.0, 1.0, 1.0))
        b = list(r.replay(f, [MS] * 3 + [2 * MS, 2 * MS], [0] * 3 + [MS, 0]))
        self.assertEqual(a[:3], b[:3])

    def test_two_virtual_workloads_have_equal_sampling_different_visibility(self):
        idle = r.virtual(1, False)
        busy = r.virtual(1, True)
        for result in (idle, busy):
            self.assertEqual(result["slots"], 6000)
            self.assertEqual(result["frames"], 12000)
            self.assertEqual(result["missed"], 0)
            self.assertFalse(result["hardware_output"])
        self.assertGreater(
            busy["publish_delay_ns"]["p99"], idle["publish_delay_ns"]["p99"]
        )
        self.assertGreater(busy["host_period_ns"]["max"], 10 * MS)
        self.assertLess(busy["host_period_ns"]["p99"], busy["direct_period_ns"]["p99"])
        self.assertGreater(busy["queue_peak"], 0)
        self.assertEqual(idle, r.virtual(1, False))
