"""Synthetic silhouettes, observation clocks and one-shot vetoes. No live inputs."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "cv2")), "vision dependencies")
class Candidate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np
        from sim import candidate_scene as scene
        from vision import candidate_watch as watch

        cv2.ocl.setUseOpenCL(False)
        cv2.setNumThreads(1)
        cls.np, cls.scene, cls.watch = np, scene, watch
        cls.pose = np.array([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0])

    def test_blind_pixels_give_no_candidate(self):
        w = self.watch
        blank = self.np.zeros((w.H, w.W), self.np.uint8)
        self.assertEqual(w.proposals(blank), [])
        for name in ("follow", "parcel"):
            src = self.scene.case(name, 16)
            gray, depth = self.scene.expose(src, self.pose, 0)
            boxes = w.proposals(gray)
            self.assertEqual(len(boxes), 1)
            self.assertEqual(boxes[0]["label"], src.target)
            self.assertGreaterEqual(boxes[0]["confidence"], 0.70)
            self.assertEqual(depth.dtype, self.np.uint16)

    def test_last_receiver_keeps_its_own_clock(self):
        from sim import candidate_stride as stride

        class Listener:
            def __init__(self, now):
                self.deadline = now
                self.now = -10

            def tick(self, now, **batch):
                self.now = now
                return now == self.deadline

        actual = [Listener(t) for t in (0, 30, 10)]
        taps = ((t, {}) for t in range(0, 40, 10))
        with patch.object(stride, "CandidateWatch", side_effect=actual):
            stride.observe("follow_person", taps, (0.0,) * 3)
        self.assertEqual([o.now for o in actual], [0, 30, 10])

    def test_white_box_visibility_is_not_identity(self):
        from sim import candidate_stride as stride
        from tools import candidate_replay as cli
        import inspect

        self.assertEqual(
            tuple(inspect.signature(stride.observe).parameters),
            ("request", "delivered", "bias"),
        )
        for name in ("wrong_start", "wrong_parcel"):
            src = self.scene.case(name, 16)

            class Clock:
                def ready(self, i):
                    return i * 5 + 4

            packets = self.scene.delivered(
                src,
                self.pose,
                self.np.tile(self.pose, (3, 1)),
                self.np.zeros((6, 3)),
                Clock(),
            )
            rows = stride.observe(cli.exercise(name), packets, (0.0,) * 3)
            self.assertEqual(len(rows), 3)
            for _, watch, _ in rows:
                self.assertFalse(watch.started)
                self.assertEqual(watch.fault, "changed")

    def test_crossing_and_occlusion(self):
        for name, expected in (("crossing", 2), ("occlusion", 0)):
            src = self.scene.case(name, 16)
            gray, _ = self.scene.expose(src, self.pose, src.onset)
            self.assertEqual(len(self.watch.proposals(gray)), expected)

    def test_hidden_substitution_has_no_visible_identity_bit(self):
        a = self.scene.case("follow", 16)
        b = self.scene.case("swap", 16)
        self.assertNotEqual(a.objects(7000)[0].owner, b.objects(7000)[0].owner)
        for i in (-150, 0, 6000, 9050):
            pair = [self.scene.expose(t, self.pose, i) for t in (a, b)]
            for x, y in zip(*pair):
                self.assertTrue(self.np.array_equal(x, y))
            self.assertEqual(
                self.scene.clearances(a, self.pose, i),
                self.scene.clearances(b, self.pose, i),
            )

    def test_overrun_includes_the_exact_terminal_state(self):
        from sim.candidate_stride import overrun

        q = self.np.tile(self.pose, (28001, 1))
        q[-1, 0] = 0.023
        value = overrun(q, 5300, dict(landings_ms=[5100, 5700], effective_ms=5674))
        self.assertEqual(value["wait_ms"], 374)
        self.assertEqual(value["peak_at_ms"], 14000)
        self.assertEqual(value["more_landings"], 1)
        self.assertAlmostEqual(value["max_planar_mm"], 23)

    def test_vector_sheet_has_no_binary_and_reconstructs_three_exposures(self):
        import xml.etree.ElementTree as ET
        from tools import candidate_sheet as sheet

        src = self.scene.case("crossing", 16)
        q = self.np.tile(self.pose, (28001, 1))
        fixture = dict(
            sense=dict(
                last_image_ms=src.onset, request_ms=src.onset + 20, reason="ambiguous"
            ),
            motion=dict(effective_ms=5674, planned=4),
            distances=dict(minimum_mm=810.0),
            response="short",
            failures=[],
            post=dict(more_landings=1, max_planar_mm=24.2),
        )
        rows = [dict(fixture, method=m) for m in ("raw", "aligned", "trend")]
        root = ET.fromstring(sheet.page(src, q, [q] * 3, rows))
        self.assertFalse(root.findall(".//{*}script"))
        self.assertFalse(root.findall(".//{*}image"))
        self.assertFalse(any("href" in el.attrib for el in root.iter()))
        frames = root.findall(".//{*}g[@class='exposure']")
        self.assertEqual(len(frames), 3)
        for frame, dt in zip(frames, (-250, 0, 1000)):
            exposure, _ = self.scene.expose(src, self.pose, src.onset + dt)
            pixels = self.np.full(exposure.shape, -1, dtype=int)
            for rect in frame.findall("{*}rect"):
                x, y, h = (int(rect.attrib[k]) for k in ("x", "y", "height"))
                self.assertEqual(rect.attrib["width"], "1")
                gray = rect.attrib["fill"][1:3]
                self.assertEqual(rect.attrib["fill"], "#" + gray * 3)
                pixels[y : y + h, x] = int(gray, 16)
            self.assertTrue(self.np.array_equal(exposure, pixels))

    def test_no_reward_for_premature_refusal_or_identity_substitution(self):
        from tools import candidate_replay as cli

        case = self.scene.case("crossing", 9)
        row = dict(
            sense=dict(reason="off_axis", veto_ms=3000),
            response="short",
            issues=[],
            distances=None,
        )
        self.assertEqual(cli.assess(case, row), ["timing", "wrong_alarm"])
        row.update(response="complete", sense=dict(reason=None, veto_ms=None))
        self.assertIn(
            "unobservable_replacement", cli.assess(self.scene.case("swap", 9), row)
        )

    def test_independent_random_streams(self):
        from tools import candidate_replay as cli

        a = {t.seed for _, _, t in cli.matrix("development")}
        b = {t.seed for _, _, t in cli.matrix("audit")}
        self.assertTrue(a.isdisjoint(b))
        self.assertEqual(len(a), 3 * (len(self.scene.CASES) - 1))
        self.assertEqual(len(b), 3 * len(a))
        for _, _, case in cli.matrix("development"):
            self.assertTrue(cli.expected(case)[0])
