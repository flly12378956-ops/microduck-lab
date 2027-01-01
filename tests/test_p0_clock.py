"""No hardware. Expected times are hand-computed; all numbers below are ns."""

from dataclasses import replace
from math import nan
import unittest

from timing import p0_clock as c

M = 1_000_000


def frame(i):
    t = 5 * i * M
    return c.Sample(i, t, t + M, t + 2 * M, t + 3 * M, (0.0, 1.0, 2.0))


class Visibility(unittest.TestCase):
    def test_decoded_is_not_published_and_last_sample_is_not_consumed_twice(self):
        q = c.Visibility(0)
        self.assertEqual(q.begin(0, 0), ())  # no sample, no new proposal
        q.put(frame(0))
        q.put(frame(1))
        latest = replace(
            frame(2), read_done=10 * M, decoded=10 * M, published=10 * M + 1
        )
        self.assertEqual([f.seq for f in q.begin(1, 10 * M)], [0, 1])
        q.put(latest)
        q.put(frame(3))
        self.assertEqual([f.seq for f in q.begin(2, 20 * M)], [2, 3])
        self.assertEqual(q.peak, 2)
        self.assertIsNone(q.fault)

    def test_future_timestamp_cannot_be_submitted_then_backdated(self):
        q = c.Visibility(0)
        q.begin(0, 0)
        q.put(frame(0))
        q.put(replace(frame(1), published=10 * M + 1))
        with self.assertRaisesRegex(c.Latched, "clock"):
            q.begin(1, 10 * M)
        with self.assertRaises(c.Latched):
            q.begin(1, 11 * M)

    def test_bad_sensor_time_value_or_frame_stops_the_stream(self):
        for bad in [
            frame(0),
            frame(2),
            replace(frame(1), gyro=(1, 2, nan)),
            replace(frame(1), gyro=(1, 2)),
            replace(frame(1), decoded=4 * M),
            replace(frame(1), published=16 * M),
            replace(frame(1), seq=True),
            replace(frame(1), capture=None),
            replace(frame(1), capture=0),
            replace(frame(1), domain="wall"),
        ]:
            q = c.Visibility(0)
            q.begin(0, 0)
            q.put(frame(0))
            with self.subTest(bad=bad), self.assertRaises(c.Latched):
                q.put(bad)
            with self.assertRaises(c.Latched):
                q.begin(1, 10 * M)

    def test_missing_stale_and_overdue_observations_never_restart(self):
        for at in (10 * M, 10 * M + 1, 20 * M):
            q = c.Visibility(0)
            q.begin(0, 0)
            if at > 10 * M:
                q.put(frame(0))
            with self.assertRaises(c.Latched):
                q.begin(1, at)
            with self.assertRaises(c.Latched):
                q.put(frame(1))

    def test_exact_boundary_visible_and_each_source_once(self):
        q = c.Visibility(0)
        q.begin(0, 0)
        q.put(frame(0))
        q.put(replace(frame(1), published=10 * M))
        self.assertEqual([x.seq for x in q.begin(1, 10 * M)], [0, 1])
        with self.assertRaises(c.Latched):
            q.begin(2, 20 * M)

    def test_unknown_capture_needs_separate_decode_publish_and_fifo_bounds(self):
        row = dict(
            seq=0,
            prev_query_ns=M,
            count_start_ns=M + 1,
            count_done_ns=2 * M,
            read_start_ns=3 * M,
            read_done_ns=4 * M,
            batch_n=1,
            batch_index=0,
            gx_raw=11,
            gy_raw=-4,
            gz_raw=0,
        )
        with self.assertRaises(ValueError):
            c.fifo(row, decoded=None, published=None)
        x = c.fifo(row, decoded=5 * M, published=6 * M)
        self.assertIsNone(x.capture)
        self.assertEqual(x.fifo_interval, (M, 2 * M))
        self.assertEqual(x.gyro, (11, -4, 0))
        self.assertEqual((x.read_done, x.decoded, x.published), (4 * M, 5 * M, 6 * M))
        for fields in [
            dict(batch_index=1),
            dict(prev_query_ns=2 * M),
            dict(read_start_ns=0),
        ]:
            with self.assertRaises(ValueError):
                c.fifo({**row, **fields}, decoded=5 * M, published=6 * M)
        with self.assertRaises(ValueError):
            c.fifo(row, decoded=4 * M - 1, published=6 * M)


class Deadlines(unittest.TestCase):
    def test_absolute_slots_do_not_inherit_last_dispatch_delay(self):
        p = c.Host(0)
        # The target for slot 2 is prepared on slot 0, well before slot 2.
        p.commit(0, 0, M, 2 * M)
        self.assertEqual(p.due(0), 2 * M)
        self.assertEqual(p.release(0, 2 * M).prepared_by, None)
        p.commit(1, 10 * M, 11 * M, 13 * M)
        self.assertEqual(p.release(1, 13 * M).late, M)
        self.assertEqual(p.due(2), 22 * M)
        self.assertEqual(p.release(2, 22 * M).prepared_by, 0)
        self.assertEqual(p.due(3), 32 * M)

    def test_unprepared_or_late_is_never_caught_up(self):
        for fail in (
            "order",
            "miss",
            "expired",
            "reversed",
            "early",
            "future",
            "bad",
            "watchdog",
        ):
            h = c.Host(0)
            h.commit(0, 0, M, 2 * M)
            with self.subTest(fail=fail), self.assertRaises(c.Latched):
                if fail == "order":
                    h.release(1, 12 * M)
                if fail == "miss":
                    h.commit(2, 20 * M, 21 * M, 22 * M)
                if fail == "expired":
                    h.commit(1, 10 * M, 19 * M, 20 * M)
                if fail == "reversed":
                    h.commit(1, 10 * M, 12 * M, 11 * M)
                if fail == "early":
                    h.release(0, M)
                if fail == "future":
                    h.release(0, 10 * M)
                if fail == "bad":
                    h.release(False, 2 * M)
                if fail == "watchdog":
                    h.watch(10 * M)
            with self.assertRaises(c.Latched):
                h.release(0, 2 * M)

    def test_commit_and_publisher_are_independent_but_cannot_use_future_goals(self):
        h = c.Host(0)
        h.commit(0, 0, M, 2 * M)
        h.release(0, 2 * M)
        h.release(1, 12 * M)
        with self.assertRaises(c.Latched):
            h.release(2, 22 * M)  # missed plan 1, inhibits even the already buffered 2

    def test_failed_input_clears_buffer_and_never_yields_a_later_slot(self):
        h = c.Host(0)
        h.commit(0, 0, M, 2 * M)
        h.stop("sensor_gap")
        with self.assertRaisesRegex(c.Latched, "sensor_gap"):
            h.release(0, 2 * M)
        self.assertFalse(h.pending)


class Watchdog(unittest.TestCase):
    def test_a_skipped_source_timestamp_with_contiguous_counter_is_an_error(self):
        q = c.Visibility(0)
        q.begin(0, 0)
        q.put(frame(0))
        with self.assertRaises(c.Latched):
            q.put(replace(frame(2), seq=1))

    def test_sample_with_no_decode_or_publish_evidence_cannot_advance(self):
        q = c.Visibility(0)
        q.begin(0, 0)
        q.put(frame(0))
        with self.assertRaises(c.Latched):
            q.put(replace(frame(1), published=None))

    def test_unpublished_value_is_not_used_for_the_pending_command(self):
        q = c.Pipeline(0)
        q.plan(0, 0)
        q.cycle(0, 1 * M, 2 * M, 0)
        q.put(frame(0))
        self.assertEqual(q.plan(1, 10 * M), (frame(0),))
        slot = q.cycle(1, 11 * M, 13 * M, 0)
        self.assertEqual(slot.sent, 12 * M)
        with self.assertRaises(c.Latched):
            q.put(replace(frame(2), seq=3))
        self.assertFalse(q.host.pending)
        with self.assertRaises(c.Latched):
            q.plan(2, 20 * M)

    def test_no_commit_after_gap_or_invalid_input(self):
        for bad in (
            "overflow",
            "sensor",
            "late",
            "fault",
            "nan",
            "skip",
            "double",
            "future",
        ):
            with self.subTest(fault=bad):
                q = c.Pipeline(0)
                q.plan(0, 0)
                q.cycle(0, M, 2 * M, 0)
                with self.assertRaises(c.Latched):
                    if bad == "sensor":
                        q.plan(1, 10 * M)
                    elif bad == "nan":
                        q.put(replace(frame(0), gyro=(nan, 1, 2)))
                    elif bad == "overflow":
                        for i in range(5):
                            q.put(frame(i))
                    elif bad == "double":
                        q.cycle(0, M, 2 * M, 0)
                    elif bad == "future":
                        q.put(frame(0))
                        q.plan(1, 10 * M)
                        q.cycle(1, 11 * M, 13 * M, -1)
                    elif bad == "skip":
                        q.plan(2, 20 * M)
                    elif bad == "fault":
                        q.put(frame(0))
                        q.plan(1, 10 * M)
                        q.cycle(1, 11 * M, 12 * M, 8 * M)
                    elif bad == "late":
                        q.put(frame(0))
                        q.plan(1, 10 * M)
                        q.cycle(1, 11 * M, 20 * M, 0)
                self.assertFalse(q.host.pending)
                with self.assertRaises(c.Latched):
                    q.host.release(1, 12 * M)

    def test_packet_release_order_instrumented_in_fifo_source(self):
        row = dict(
            seq=0,
            prev_query_ns=0,
            count_start_ns=M,
            count_done_ns=M,
            read_start_ns=M,
            read_done_ns=2 * M,
            batch_n=2,
            batch_index=0,
            gx_raw=2,
            gy_raw=1,
            gz_raw=3,
        )
        q = c.FifoAdapter()
        self.assertEqual(q.record(row, decoded=2 * M, published=3 * M).capture, None)
        with self.assertRaises(c.Latched):
            q.record(
                {**row, "seq": 1, "batch_index": 0}, decoded=3 * M, published=4 * M
            )
        with self.assertRaises(c.Latched):
            q.record(
                {**row, "seq": 1, "batch_index": 1}, decoded=3 * M, published=4 * M
            )

    def test_valid_fifo_batch_and_unfinished_batch(self):
        rows = [
            dict(
                seq=i,
                prev_query_ns=0,
                count_start_ns=M,
                count_done_ns=M,
                read_start_ns=M,
                read_done_ns=2 * M,
                batch_n=2,
                batch_index=i,
                gx_raw=2,
                gy_raw=1,
                gz_raw=3,
            )
            for i in range(2)
        ]
        q = c.FifoAdapter()
        for i in range(2):
            packet = q.record(rows[i], decoded=(i + 3) * M, published=(i + 4) * M)
            self.assertEqual(packet.published, (i + 4) * M)
        self.assertEqual(q.finish(), 2)
        q = c.FifoAdapter()
        q.record(rows[0], decoded=4 * M, published=5 * M)
        with self.assertRaises(c.Latched):
            q.finish()
