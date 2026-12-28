"""Offline-only checks for V23.4 R2. No user files or devices are read."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

HAS_GEOM = all(find_spec(p) is not None for p in ("numpy", "manifold3d"))
if HAS_GEOM:
    from tools import build_cover as hood
    from tools import check_head_routes as routes
    from tools import build_service_parts as core
    from tools import build_side_mounts as side


@unittest.skipUnless(HAS_GEOM, "optional numpy and manifold3d required")
class R2Test(unittest.TestCase):
    def test_original_guard_rejects_wrong_content_duplicates_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                core.generate(root, root)
            tail = core.SOURCES["F00"][0]
            (root / tail).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Unexpected model"):
                core.input_paths(root)
            (root / ("duplicate__" + tail)).touch()
            with self.assertRaisesRegex(ValueError, "Expected one original"):
                core.input_paths(root)

    def test_xl330_plate_check_rejects_blind_or_thinned_seats(self):
        a = core.box((31, -28, 322.1279766), (54, 9, 325.1279766))
        b = core.box((-14.27151075, -28, 299), (-11.27151075, 9, 323))
        c = core.box((34, 18.65, 303), (71, 21.65, 326))
        for x in (-8, 8):
            for y in (-22.5, 7.5):
                u, v = 42.34848925 - x, -2.25 + y
                a -= core.cyl((u, v, 321), (u, v, 326), 1.13)
                z = 310.6279766 - x
                b -= core.cyl((-15, v, z), (-10, v, z), 1.13)
                u, z = 44.72848925 - y, 314.5279766 - x
                c -= core.cyl((u, 18, z), (u, 22, z), 1.13)
        parts = {"U09R": a, "U10R": b + c}
        rows = core.xl330_lands(parts)
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(row["samples"] for row in rows.values()), 1152)
        for row in rows.values():
            self.assertEqual(row["min_mm"], 3.0)
            self.assertEqual(row["max_mm"], 3.0)
        with self.assertRaisesRegex(ValueError, "obstructs"):
            core.xl330_lands({**parts, "U09R": a.translate((0.25, 0, 0))})
        with self.assertRaisesRegex(ValueError, "seat"):
            core.xl330_lands({**parts, "U10R": b + c.translate((0, 0.05, 0))})
        lid = core.box((33, -26, 324.95), (36, -23, 325.12))
        with self.assertRaisesRegex(ValueError, "obstructs"):
            core.xl330_lands({**parts, "U09R": a + lid})
        trim = core.box((34, 21.4, 303), (71, 21.8, 326))
        with self.assertRaisesRegex(ValueError, "seat"):
            core.xl330_lands({**parts, "U10R": b + (c - trim)})

    def test_binary_stl_round_trip_and_corruption(self):
        obj = core.box((-8, 3, 111), (7, 9, 115))
        blob, row, world = core.make_stl(obj, (90, 0, 0), "TEST")
        self.assertEqual(row["components"], 1)
        self.assertEqual(sha256(blob).hexdigest(), row["sha256"])
        self.assertAlmostEqual(world.volume(), 360)
        self.assertAlmostEqual((world ^ obj).volume(), 360)
        with self.assertRaisesRegex(ValueError, "triangle count"):
            core.decode(blob[:-1])
        with self.assertRaisesRegex(ValueError, "vertex"):
            core.decode(blob[:96] + bytes.fromhex("0000c07f") + blob[100:])
        with self.assertRaisesRegex(ValueError, "positive component"):
            core.one_body(obj + obj.translate((0, 0, 10)))

    def test_captive_nuts_can_enter_from_beak_but_not_from_above(self):
        floor = core.box((-14.27, -29.75, 327.2), (77.728, 26.65, 330.2))
        holes = [(-7, 15), (-7, -20), (72, 15)]
        for x, y in holes:
            floor -= core.cyl((x, y, 326), (x, y, 333), 1.70)
        fixture = core.roof_sockets(floor)
        _, _, part = core.make_stl(fixture, (180, 0, 0), "TEST")
        for x, y in holes:
            nut = core.hex_z(x, y, 324.52, 326.92, 5.5)
            travel = core.mf.Manifold.batch_hull([nut, nut.translate((18, 0, 0))])
            self.assertLess((part ^ travel).volume(), 0.003)
            self.assertGreater((part ^ nut.translate((0, 0, 3))).volume(), 10)
            rod = core.cyl((x, y, 320), (x, y, 333), 1.50)
            self.assertLess((part ^ rod).volume(), 0.003)

    def test_seven_optional_pieces_match_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"
            data = side.generate(dest)
            self.assertEqual(
                data, json.loads((dest / "report.json").read_text(encoding="utf8"))
            )
            self.assertEqual(len(data["parts"]), 6)
            self.assertEqual(sum(row["quantity"] for row in data["parts"].values()), 7)
            self.assertEqual(len(data["probe_overlap_mm3"]), 24)
            self.assertLessEqual(max(data["probe_overlap_mm3"].values()), 0.003)
            for piece, row in data["parts"].items():
                n = row["quantity"]
                raw = (dest / f"ASA__{n}pc__{piece}_R2_mm.stl").read_bytes()
                self.assertIn(b"ASA", raw[:80])
                self.assertEqual(row["sha256"], sha256(raw).hexdigest())
                self.assertEqual(core.decode(raw).num_tri(), row["facets"])
            with self.assertRaises(FileExistsError):
                side.generate(dest)

    def test_hood_keeps_four_mounts_and_clears_dc_plug(self):
        side = core.box((-86, -55.5, 190.5), (-40, -53.5, 230))
        for x in (-71, -54):
            side -= core.cyl((x, -70, 196), (x, -45, 196), 1.10)
        # Work with a synthetic wall. No physical board or original STL required.
        self.assertRaisesRegex(ValueError, "j16", hood.validate, side, side)
        cut = hood.hood_service(side)
        _, _, actual = core.make_stl(cut, (0, 180, 0), "C20S")
        checks = hood.validate(actual, side)
        self.assertEqual(len(checks), 7)
        self.assertLess(max(checks.values()), 0.003)

    def test_head_routing_neutral_and_extremes(self):
        for state in [(0, 0, 0, 0, 0), (-8, 10, -15, -6, 18), (8, -10, 15, 6, 0)]:
            ways = routes.segments_at(state)
            for curve, target in zip(ways, [205.0, 97.0, 113.53734797]):
                self.assertAlmostEqual(routes.length(curve), target, places=4)
            d3, d4, _ = ways
            self.assertGreater(
                routes.distance(routes.resample(d3, 0.5), routes.resample(d4, 0.5)), 5.0
            )
        home = routes.segments_at((0, 0, 0, 0, 0))
        self.assertAlmostEqual(home[0][-1, 0], 58.0, places=5)
        self.assertAlmostEqual(home[1][-1, 2], 325.5, places=5)
        self.assertAlmostEqual(home[2][-1, 1], 34.0, places=5)
        with self.assertRaises(ValueError):
            routes.segments_at([0, 0, 0, 0, float("nan")])
        with self.assertRaises(ValueError):
            routes.fit(lambda x: home[0], 250.0, 0.0, 1.0)

    def test_right_and_left_anchor_cannot_be_mirrored(self):
        a, b = side.anchor(False), side.anchor(True)
        probe = core.cyl((0, 69, 205.5), (0, 78, 205.5), 1.50)
        self.assertLess((a ^ probe).volume(), 0.003)
        self.assertGreater((b ^ probe.mirror((0, 1, 0))).volume(), 1)
        self.assertLess(
            (b ^ probe.translate((4, 0, 0)).mirror((0, 1, 0))).volume(), 0.003
        )


if __name__ == "__main__":
    unittest.main()
