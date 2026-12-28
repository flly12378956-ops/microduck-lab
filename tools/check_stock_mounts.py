"""Read-only geometry checks for the five unmodified V23.4 print-oriented STLs.

Optional dependencies: numpy and manifold3d. See docs/assembly-v23-4.md.
All distances are millimetres. A clear sample never certifies assembly or motion.
"""

from __future__ import annotations

import argparse
from collections import deque
import itertools
import json
import math
from pathlib import Path
import sys


# Print-space extents, mesh volume, triangle count. Guard against edited or
# re-oriented parts. These are plausibility checks, not proof of file identity.
STOCK = {
    "F00": ((181.0993, 135, 80.6542), 149895.990, 37742),
    "U08": ((31, 38, 8), 4041.287, 3692),
    "U09": ((42.62, 40, 25), 5331.030, 3780),
    "U11": ((20.994, 66.498, 3), 2175.926, 2756),
    "U14": ((22, 93, 10), 7998.587, 2534),
}
LIMIT = 0.001  # mm^3. Numerical screen for nut and screw intersections.


def discover(directory):
    if not directory.is_dir():
        raise ValueError("Expected an unpacked STL directory")
    matches = {key: [] for key in STOCK}
    for item in directory.rglob("*"):
        if item.is_file() and item.suffix.lower() == ".stl":
            key = item.stem.split("__")[-1].split("_")[0]
            if key in matches:
                matches[key].append(item)
    bad = [key for key, found in matches.items() if len(found) != 1]
    if bad:
        raise ValueError("Need exactly one stock STL for each of " + ", ".join(bad))
    return {key: found[0] for key, found in matches.items()}


def directions():
    """A 15 degree azimuth/elevation grid with each pole only once."""
    for el in range(-90, 91, 15):
        for az in range(0, 360, 360 if abs(el) == 90 else 15):
            a, b = math.radians(az), math.radians(el)
            yield (math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b))


def load_stl(path, key=None):
    # Binary STL xyz triplets in the supplied manufacturing orientation.
    size = path.stat().st_size
    if not 84 <= size <= 64 * 1024 * 1024:
        raise ValueError("Unexpected STL size")
    with path.open("rb") as f:
        head = f.read(84)
        count = int.from_bytes(head[80:], "little")
        if size != 84 + 50 * count or count < 4:
            raise ValueError("Expected a complete binary STL")
        fmt = np.dtype([("normal", "<f4", (3,)), ("xyz", "<f4", (3, 3)), ("attr", "<u2")])
        raw = np.frombuffer(f.read(), dtype=fmt)["xyz"].reshape(-1, 3)
    if not np.isfinite(raw).all():
        raise ValueError("Invalid STL coordinates")
    v, index = np.unique(raw, axis=0, return_inverse=True)
    m = mf.Manifold(mf.Mesh64(np.ascontiguousarray(v, dtype="float64"),
                              np.ascontiguousarray(index.reshape(-1, 3), dtype="uint64")))
    if m.status() != mf.Error.NoError or m.is_empty() or m.volume() <= 0:
        raise ValueError("A closed oriented mesh is required")
    if key:
        extent, volume, n = STOCK[key]
        if (count != n or abs(m.volume() - volume) > 0.05
                or not np.allclose(m.bounding_box(), [0, 0, 0, *extent], rtol=0, atol=0.001)):
            raise ValueError(f"{key} failed stock orientation, volume or triangle check")
    return m


def overlap(a, b):
    result = a ^ b
    v = result.volume()
    if result.status() != mf.Error.NoError or not math.isfinite(v) or v < -1e-5:
        raise ValueError("Invalid Boolean result")
    return max(v, 0.0)


def nut(height, spin, lateral):
    # Model a hexagon with 5.5 mm across flats and a simplified bore.
    shape = mf.Manifold.cylinder(height, 5.5 / math.sqrt(3), circular_segments=6, center=True)
    hole = mf.Manifold.cylinder(height + 1, 1.2, circular_segments=32, center=True)
    result = (shape - hole).rotate([0, 0, spin])
    return result.rotate([90, 0, 0]) if lateral else result


def directions_screen(part, shape, distances):
    at_seat = overlap(part, shape)
    if at_seat > LIMIT:
        return {"seat_mm3": round(at_seat, 6), "directions": 0, "blocked": 0,
                "status": "SEAT_INTERFERENCE"}
    blocked = total = 0
    for direction in directions():
        total += 1
        for distance in distances:
            if overlap(part, shape.translate(np.multiply(direction, distance))) > LIMIT:
                blocked += 1
                break
    return {"seat_mm3": round(at_seat, 6), "directions": total, "blocked": blocked,
            "status": "ALL_TESTED_BLOCKED" if blocked == total else "INSPECT_CANDIDATE"}


def tilt_screen(part, origin, budget=60_000):
    """Flood the local 6-D grid from one seated M3 nut, not a continuous sweep."""
    fixed = part.translate(-np.asarray(origin))
    shape = nut(2.4, 30, True)
    base = (0,) * 6
    todo = deque([base])
    seen = {base}
    poses = 0
    tested = 0
    status = "NO_GRID_EXIT"
    while todo:
        if tested >= budget:
            status = "BUDGET_LIMIT"
            break
        point = todo.popleft()
        tested += 1
        offset = np.array(point[:3]) * 0.05
        angles = point[3:]
        if overlap(shape.rotate(angles).translate(offset), fixed) > 1e-5:
            continue
        poses += 1
        if max(map(abs, offset)) > 6 or max(map(abs, angles)) >= 90:
            status = "GRID_BOUNDARY_REACHED"
            break
        for axis, sign in itertools.product(range(6), (1, -1)):
            neighbor = point[:axis] + (point[axis] + sign,) + point[axis + 1:]
            if neighbor not in seen:
                todo.append(neighbor)
                seen.add(neighbor)
    if poses == 0 and tested:
        status = "SEAT_INTERFERENCE"
    return dict(tested=tested, accepted=poses, status=status)


def mounts(parts, tilt=False):
    # Co-ordinates are local to the stock print sheets. U08 is inverted in Z.
    rows = []
    for key, xs, ys, z in [
        ("U08", [9.5, 21.5], [3.66, 34.34], 4),
        ("U14", [6, 16], [3.65, 89.35], 5),
    ]:
        model = nut(2.4, 30, True)
        for x, y in itertools.product(xs, ys):
            res = directions_screen(parts[key], model.translate([x, y, z]), [.8, 1.6, 3.2, 5.6, 8])
            if tilt:
                res["tilt"] = tilt_screen(parts[key], [x, y, z])
            rows.append(dict(part=key, print_xyz_mm=[x, y, z], **res))
    frame = parts["F00"].translate([-99.6, -67.5, 129.845827355])
    for y, spin in itertools.product([-35.75, 41.25], [0, 15, 30, 45]):
        model = nut(4, spin, False).translate([-43.5, y, 183.995827])
        res = directions_screen(frame, model, [.8, 1.6, 3.2, 4.8, 6.4, 8, 10, 12])
        rows.append(dict(part="J20_on_F00", y_mm=y, spin_deg=spin, **res))
    return rows


def tip_screen(u08):
    """3 mm smooth cylinder starting 3 mm outside the bridge at each cheek."""
    rows = []
    for length in [9.0, 9.5, 10.0]:
        hits = []
        blank = mf.Manifold.cylinder(length, 1.5, circular_segments=80)
        for x, side in itertools.product([9.5, 21.5], [1, -1]):
            body = blank.rotate([90 * side, 0, 0]).translate([x, 19 + side * 22, 4])
            hits.append(overlap(u08, body))
        rows.append(dict(length_mm=length, hits=sum(q > LIMIT for q in hits),
                         worst_mm3=round(max(hits), 5)))
    return rows


def s05(parts):
    """Check a 6 mm screw at 12 seats against nominal 3 mm max horn depth."""
    result = []
    for key, axis, lo, hi, x, y in [
        ("U08", 2, -1, 3.5, 15.5, 16.75),
        ("U09", 0, 39, 43, 27.5, 14.5),
        ("U11", 2, -1, 4, 10.5, 56.0),
    ]:
        sizes = []
        for dx, dy in [(6, 0), (-6, 0), (0, 6), (0, -6)]:
            for i in range(48):
                a = math.radians(7.5 * i + .07)
                uv = [x + dx + 1.62 * math.cos(a), y + dy + 1.62 * math.sin(a)]
                start, end = np.insert(uv, axis, lo), np.insert(uv, axis, hi)
                ray = parts[key].ray_cast(start, end)
                if len(ray) != 2:
                    raise ValueError(f"Unexpected S05 cross section in {key}")
                sizes.append(abs(ray[1].position[axis] - ray[0].position[axis]))
        result.append(dict(part=key, holes=4, min_mm=round(min(sizes), 4),
                           max_mm=round(max(sizes), 4),
                           nominal_margin_mm=round(3 - (6 - min(sizes)), 4)))
    return result


def neck_screen(frame, folder):
    """Optional 25-piece XL430 export. Keep the manufacturer's local axes."""
    theta = math.radians(20)
    c, s = math.cos(theta), math.sin(theta)
    transform = [[-c, s, 0, 68], [0, 0, -1, 0], [-s, -c, 0, 197]]
    files = [folder / f"XL430_new_solid{i}.stl" for i in range(25)]
    if not all(p.is_file() for p in files):
        raise ValueError("Expected 25 separately exported XL430_new_solid<N>.stl files")
    solids = [load_stl(path).transform(transform) for path in files]
    m = mf.Manifold.batch_boolean(solids, mf.OpType.Add)
    if (m.status() != mf.Error.NoError
            or abs(sum(q.volume() for q in solids) - 43877.674) > 0.05
            or not np.allclose(m.bounding_box(), [43.237, -20.9, 182.239, 84.554, 20, 234.314],
                               atol=.001, rtol=0)):
        raise ValueError("Unexpected XL430 export or axes")
    fixed = frame.translate([-99.6, -67.5, 129.845827355])
    v = [overlap(m.translate([0, 0, i / 4]), fixed) for i in range(121)]
    lateral = []
    for slope, angle in itertools.product([0., .05, -.05, .2, -.2], range(0, 360, 5)):
        a = math.radians(angle)
        d = np.array([math.cos(a), slope, math.sin(a)])
        lateral.append(overlap(m.translate(2 * d / np.linalg.norm(d)), fixed))
    pivot = np.array([68., 0., 197.])
    body = m.translate(-pivot)
    tilted = [
        overlap(body.rotate(np.eye(3)[axis] * sign * deg).translate(pivot), fixed)
        for axis, sign, deg in itertools.product((0, 2), (-1, 1), (.25, .5, 1., 2., 5.))
    ]
    # Independent section through the two parallel arms, 8 mm above the seat.
    line = [[70.75, y, 205] for y in (-25, 25)]
    fork = sorted(h.position[1] for h in fixed.ray_cast(*line))
    ends = sorted(h.position[1] for h in m.translate([0, 0, 8]).ray_cast(*line))
    if len(fork) != 4 or len(ends) < 2:
        raise ValueError("Unexpected F00 section at the neck")
    return dict(seat_mm3=round(v[0], 6), up_8mm_mm3=round(v[32], 4),
                fork_gap_mm=round(fork[2] - fork[1], 3),
                unseated_span_mm=round(ends[-1] - ends[0], 3),
                fixed_pivot_tilts=len(tilted), tilt_hits=sum(q > 1e-5 for q in tilted),
                vertical_samples=len(v), vertical_hits=sum(q > 1e-5 for q in v),
                translated_samples=len(lateral), translated_hits=sum(q > 1e-5 for q in lateral),
                min_translated_mm3=round(min(lateral), 4))


def report(files, xl430=None, tilt=False):
    parts = {k: load_stl(p, k) for k, p in files.items()}
    return {
        "scope": "sampled_geometry_only",
        "hardware_release": False,
        "nut_trials": mounts(parts, tilt),
        "U08_screw": tip_screen(parts["U08"]),
        "S05_XL330": s05(parts),
        "F00_N0": neck_screen(parts["F00"], xl430) if xl430 else "NOT_TESTED",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="unpacked stock V23.4 STL directory")
    parser.add_argument("--xl430", type=Path, help="optional directory with 25 XL430 exports")
    parser.add_argument("--tilt", action="store_true",
                        help="also explore local translations and rotations at U08 and U14")
    args = parser.parse_args()
    try:
        files = discover(args.directory)
        global np, mf
        import numpy as np
        import manifold3d as mf

        print(json.dumps(report(files, args.xl430, args.tilt), indent=2, allow_nan=False))
    except ImportError:
        parser.error("This optional audit requires numpy and manifold3d")
    except (ValueError, RuntimeError, OSError) as exc:
        print("No valid result:", exc, file=sys.stderr)
        return 2
    return 0  # The report was generated. This is not a physical safety signal.


if __name__ == "__main__":
    raise SystemExit(main())
