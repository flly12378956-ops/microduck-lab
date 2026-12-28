"""V23.4 service parts. Coordinates in mm, X toward the beak, Y toward the left."""

from pathlib import Path
import hashlib
import json
import math
import numpy as np
import manifold3d as mf


def box(a, b):
    return mf.Manifold.cube(np.subtract(b, a)).translate(a)


def cyl(a, b, r, n=64):
    a, b = np.array(a, float), np.array(b, float)
    h = float(np.linalg.norm(b - a))
    z = (b - a) / h
    up = np.eye(3)[np.argmin(abs(z))]
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return mf.Manifold.cylinder(h, r, circular_segments=n).transform(
        np.c_[x, np.cross(z, x), z, a]
    )


def fillet_tool(points, rad):
    shapes = [cyl(a, b, rad, 48) for a, b in zip(points, points[1:])]
    shapes.extend(mf.Manifold.sphere(rad, 48).translate(a) for a in points[1:-1])
    return mf.Manifold.batch_boolean(shapes, mf.OpType.Add)


def ribbon(path, normal, r=2.15, half=2.60):
    # Three contacts at 2.50 pitch. The centre wire alone is insufficient.
    delta = np.asarray(normal, float) * half
    path = np.asarray(path, float)
    caps = [
        mf.Manifold.batch_hull(
            [mf.Manifold.sphere(r, 36).translate(q + s * delta) for s in (-1, 1)]
        )
        for q in path
    ]
    return mf.Manifold.batch_boolean(
        [mf.Manifold.batch_hull([u, v]) for u, v in zip(caps, caps[1:])], mf.OpType.Add
    )


def hex_z(x, y, z0, z1, af):
    return mf.Manifold.cylinder(
        z1 - z0, af / math.sqrt(3), circular_segments=6
    ).translate((x, y, z0))


def hex_y(x, z, y0, y1, af):
    return (
        mf.Manifold.cylinder(y1 - y0, af / math.sqrt(3), circular_segments=6)
        .rotate((0, 0, 30))
        .rotate((-90, 0, 0))
        .translate((x, y0, z))
    )


def tray_pockets(a):
    # Side-loaded M3 nyloc + independent washer race. Keep the upper counterface.
    for sign, y in ((1, 41.25), (-1, -35.75)):
        x = -43.5
        y0, y1 = sorted((y - sign * 5.45, y + sign * 14.0))
        a += box((x - 5.8, y0, 178.95), (x + 5.8, y1, 186.84))
        # Top levels are referenced to the underside Z 186.495827.
        yn = sorted((y - sign * 3.55, sign * 70))
        yw = sorted((y - sign * 3.87, sign * 70))
        a -= box((x - 3.00, yn[0], 181.45), (x + 3.00, yn[1], 186.12))
        a -= box((x - 3.87, yw[0], 185.38), (x + 3.87, yw[1], 186.49583))
        a -= cyl((x, y, 179.10), (x, y, 191.0), 1.86)
    # Continue the two shallow washer recesses to the beak-facing edge.
    for y in (41.25, -35.75):
        a -= box((5.05, y - 3.95, 186.18), (19.0, y + 3.95, 186.85))
    # Two upper corner retainers are loaded from above before the tray.
    for y in (-35.0, 35.0):
        x = -76
        a += box((x - 5, y - 5.4, 183.40), (x + 5.0, y + 5.4, 189.45))
        a -= hex_z(x, y, 185.48, 191, 5.96)
        a -= cyl((x, y, 189.30), (x, y, 191.0), 3.88)
        a -= cyl((x, y, 182.3), (x, y, 191.0), 1.95)
    return a


def neck_parts(frame):
    # Remove only the passive +Y fork. Negative Y still carries the output horn.
    region = box((18.0, 17, 175), (95, 40, 220))
    base = frame - region
    tip = frame ^ box((40.0, 17, 175), (95, 26.0, 220))
    seat = box((12.7, 13.0, 180.45), (42.20, 20.0, 190.12))
    foot = box((18.50, 20.0, 180.00), (43.20, 28.00, 192.45))
    arm = tip + foot
    # Keep 0.50 mm of longitudinal entry relief at the fixed rear wall.
    arm -= box((17, 17, 176), (42.23, 20.0, 196))
    for x in (24.2, 36.5):
        z = 185.45
        seat -= hex_y(x, z, 12.90, 15.8, 5.96)
        seat -= cyl((x, 18.02, z), (x, 20.30, z), 3.70)
        arm += cyl((x, 18.43, z), (x, 20.2, z), 3.32)
        bore = cyl((x, 12, z), (x, 29, z), 1.80)
        arm -= bore
        seat -= bore
    # Spread the new arm reaction to the original transverse wall at x=0.
    heel = box((-1.0, 8.8, 180.8), (18.0, 22.8, 188.8))
    base = tray_pockets(base + heel + seat)
    return base, arm


def head_parts(bridge, skeleton):
    # Round-bottom channels open toward the servo. Do not change the 3 mm lands.
    y = -11.25
    z = 321.1279766
    bend = [
        (28.6 - 5 * math.sin(t), y - 5 + 5 * math.cos(t), z)
        for t in np.linspace(0, math.pi / 2, 10)
    ]
    relief = ribbon([(61, y, z), *bend, (23.6, -33.0, z)], (0, 1, 0))
    bridge -= relief
    # H1 upper wire exits through a notch at the *edge* of the top plate.
    x = -10.27151075
    skeleton -= ribbon([(x, y, 294), (x, y, 329)], (0, 1, 0))
    skeleton -= box((-16.0, y - 4.65, 320.20), (x, y + 4.65, 334))
    skeleton -= mf.Manifold.batch_hull(
        [cyl((x, y + t, 320.20), (x, y + t, 334), 2.05) for t in (-2.6, 2.6)]
    )
    # Only the lower H2 connector is used.
    skeleton -= ribbon(
        [(53.72848925, 22.65, 295), (53.72848925, 22.65, 308.5)], (1, 0, 0)
    )
    # Restore bending stiffness away from the sockets. Keep access to the roof hardware.
    bridge += box((14.75, 8.8, 316.5), (56.8, 11.55, 325.10))
    skeleton += box((-7.5, 21.45, 329.95), (76.0, 24.4, 336.9))
    skeleton += box((-1.5, -32.30, 327.35), (76.5, -28.55, 330.20))
    skeleton += box((-1.5, -32.30, 330.0), (30.5, -29.05, 335.20))

    def web(x0, x1, y0, y1, z0, z1):
        return mf.Manifold.batch_hull(
            [
                box((x0, y0, z0), (x0 + 2.9, y1, z1)),
                box((x0, y0, z1 - 3.0), (x1, y1, z1)),
            ]
        )

    bridge += box((14.85, 5.35, 306.5), (17.63, 10.2, 323.0))
    skeleton += web(-14.0, -4.5, 8.80, 11.55, 301.0, 327.8)
    skeleton += web(-14.0, -4.5, -29.15, -27.75, 301.0, 327.8)
    # Radius relief at the outboard edge of the yaw plate facing the roll cage.
    bridge -= box((13.0, -40.0, 314.0), (59.0, -28.0, 330.0))
    # The stock channel ended on exactly the same X planes as the bridge.
    skeleton -= box((13.20, -28.38, 326.4), (58.9, -17.0, 330.25))
    return bridge, roof_sockets(skeleton)


def roof_sockets(skeleton):
    # Slide-in M3 nuts. All three openings face +X. Keep the original 3 mm roof lands.
    for x, y in ((-7.0, 15.0), (-7.0, -20.0), (72.0, 15.0)):
        hi = y + 4.6 if y > 0 else -15.72
        x1 = x + 5.0 if x < 0 else 77.60
        shell = box((x - 5.20, y - 4.60, 322.8), (x1, hi, 327.75))
        if x > 0:
            shell -= box((65, 7, 321), (69.85, 21, 324.95))
        shell -= box((x - 3.44, y - 2.97, 324.30), (x1 + 1, y + 2.97, 327.21))
        shell -= cyl((x, y, 322.1), (x, y, 328.0), 1.95)
        skeleton += shell
    return skeleton


# The three accepted originals are exact binary STLs in the V23.4 print frame, mm.
SOURCES = {
    "F00": (
        "F00_integrated_torso_cradles.stl",
        "c2b50ef6b7efcece4c016dcb8fd76a502543f388d92da4be41bb6146bf238114",
    ),
    "U09": (
        "U09_yaw_case_to_roll_horn_frame.stl",
        "ef2a01aab39f5a5b2b50612a068daa493d62386e84402a22308b59a7b89ac282",
    ),
    "U10": (
        "U10_roll_case_jaw_case_head_skeleton.stl",
        "1fb96738610f5c6362fbff65e7c53a23600f52e5041fd2e8758e1bdcffd20f9c",
    ),
}
POSES = {
    "F00A": (90, 0, 0),
    "F00L": (-90, 0, 0),
    "U09R": (180, 0, 0),
    "U10R": (180, 0, 0),
}
TRI = np.dtype([("normal", "<f4", (3,)), ("xyz", "<f4", (3, 3)), ("attr", "<u2")])


def input_paths(folder):
    paths = {}
    for key, (tail, expected) in SOURCES.items():
        found = [p for p in folder.rglob("*.stl") if p.name.split("__")[-1] == tail]
        if len(found) != 1:
            raise ValueError("Expected one original " + key)
        src = found[0]
        if (
            src.stat().st_size > 8_000_000
            or hashlib.sha256(src.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("Unexpected model, orientation or revision for " + key)
        paths[key] = src
    return paths


def one_body(obj):
    if (
        obj.status() != mf.Error.NoError
        or obj.is_empty()
        or not math.isfinite(obj.volume())
        or obj.volume() <= 0
        or len(obj.decompose()) != 1
    ):
        raise ValueError("Expected one closed positive component")
    return obj


def decode(data):
    n = int.from_bytes(data[80:84], "little")
    if n < 4 or len(data) != 84 + 50 * n:
        raise ValueError("Invalid triangle count")
    raw = np.frombuffer(data, dtype=TRI, offset=84)["xyz"]
    if not np.isfinite(raw).all():
        raise ValueError("Invalid vertex")
    v, idx = np.unique(raw.reshape(-1, 3), axis=0, return_inverse=True)
    return one_body(
        mf.Manifold(
            mf.Mesh64(v.astype(np.float64), idx.reshape(-1, 3).astype(np.uint64))
        )
    )


def assemble(paths):
    frame, bridge, cage = (decode(paths[k].read_bytes()) for k in ("F00", "U09", "U10"))
    frame = frame.translate((-99.6, -67.5, 129.84582735500854))
    bridge = bridge.rotate((0, 180, 0)).translate(
        (57.34848925, -29.74999996, 325.12797656)
    )
    cage = cage.rotate((0, 180, 0)).translate((77.72848921, -29.74999996, 330.2))
    a, b = neck_parts(frame)
    c, d = head_parts(bridge, cage)
    return dict(F00A=one_body(a), F00L=one_body(b), U09R=one_body(c), U10R=one_body(d))


def edge_check(points):
    v, inv = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
    f = inv.reshape(-1, 3).astype(np.int64)
    first = f.flatten()
    last = np.roll(f, -1, axis=1).flatten()
    forward = np.sort(first * len(v) + last)
    reverse = np.sort(last * len(v) + first)
    if (
        np.any(first == last)
        or np.any(np.diff(forward) == 0)
        or not np.array_equal(forward, reverse)
    ):
        raise ValueError("An edge is not used exactly twice in opposite directions")


def make_stl(obj, rot, code):
    # Quantise to binary STL coordinates, rebuild connectivity, then write *that* mesh.
    # Degenerate facets at coincident float32 vertices must never be sent to the slicer.
    if len(rot) != 3 or sum(a != 0 for a in rot) > 1:
        raise ValueError("Single-axis print rotations only")
    if not code.isascii() or len(code) > 25:
        raise ValueError("Unexpected part name")
    at = one_body(obj.rotate(rot))
    offset = np.array(at.bounding_box()[:3])
    original = one_body(at.translate(-offset))
    work = original.simplify(0.00015)
    for _ in range(5):
        buf = work.to_mesh64()
        points = buf.vert_properties[:, :3][buf.tri_verts].astype("<f4")
        xyz = points.astype("float64")
        normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        length = np.linalg.norm(normal, axis=1)
        records = np.zeros(len(points), dtype=TRI)
        records["xyz"] = points
        records["normal"] = normal / np.maximum(length[:, None], 1.0e-30)
        header = (
            "Microduck V23.4 R2 " + code + " / mm / one PA6-CF fit prototype"
        ).encode("ascii")
        data = (
            header.ljust(80, b" ")
            + len(points).to_bytes(4, "little")
            + records.tobytes()
        )
        back = decode(data)
        if (length > 2.0e-9).all() and back.num_tri() == len(points):
            edge_check(points)
            break
        work = back.simplify(0.0003)
    else:
        raise ValueError("Cannot cleanly round-trip " + code)
    if not np.allclose(
        back.bounding_box(), original.bounding_box(), rtol=0, atol=0.005
    ):
        raise ValueError("Bounds changed")
    if abs(back.volume() - original.volume()) > 0.10:
        raise ValueError("Volume changed")
    inverse = back.translate(offset).rotate(tuple(-a for a in rot))
    meta = dict(
        name=code,
        sha256=hashlib.sha256(data).hexdigest(),
        axes_deg=list(rot),
        origin_mm=offset.tolist(),
        size_mm=list(back.bounding_box()[3:]),
        volume_mm3=back.volume(),
        delta_mm3=back.volume() - original.volume(),
        facets=len(points),
        min_area_mm2=length.min() / 2,
        components=1,
        edge_pairs_verified=True,
    )
    return data, meta, inverse


def acceptance(parts):
    a, b, v, t = (parts[k] for k in ("F00A", "F00L", "U09R", "U10R"))
    rows = {}

    def test(key, probe, solid):
        cut = probe ^ solid
        if cut.status() != mf.Error.NoError:
            raise ValueError("Intersection error " + key)
        rows[key] = max(0.0, cut.volume())
        if rows[key] > 0.02:
            raise ValueError("Probe blocked " + key)

    test("fork_seat", b, a)
    for x in (24.2, 36.5):
        z = 185.45
        test("nut_" + str(x), hex_y(x, z, 9.0, 15.8, 5.5), a)
        test("boss_" + str(x), cyl((x, 18.43, z), (x, 19.99, z), 3.32), a)
        probe = cyl((x, 12, z), (x, 32, z), 1.5)
        test("m3a_" + str(x), probe, a)
        test("m3b_" + str(x), probe, b)
    for sign, cy in ((1, 41.25), (-1, -35.75)):
        x = -43.5
        washer = cyl((x, cy, 185.99583), (x, cy, 186.49583), 3.5)
        nut = (
            hex_z(0, 0, 181.99583, 185.99583, 5.5)
            .rotate((0, 0, 30))
            .translate((x, cy, 0))
        )
        for label, s in (("washer_", washer), ("locknut_", nut)):
            test(
                label + str(sign),
                mf.Manifold.batch_hull([s, s.translate((0, sign * 42, 0))]),
                a,
            )
        for label, probe in (
            (
                "corner_washer",
                cyl((-76, 35 * sign, 189.99583), (-76, 35 * sign, 215.0), 3.50),
            ),
            ("corner_nut", hex_z(-76, 35 * sign, 185.99583, 215.0, 5.5)),
            ("front_washer", cyl((9, cy, 186.34583), (9, cy, 186.84583), 3.5)),
        ):
            test(label + str(sign), probe, a)
    for off in (-2.5, 0, 2.5):
        y = -11.25 + off
        test(
            "yaw_" + str(off), cyl((18.0, y, 321.12798), (59.0, y, 321.12798), 0.85), v
        )
        test(
            "roll_" + str(off), cyl((-10.27151, y, 295), (-10.27151, y, 325.5), 0.85), t
        )
        test(
            "jaw_" + str(off),
            cyl((53.72849 + off, 22.65, 303.0), (53.72849 + off, 22.65, 306.53), 0.85),
            t,
        )
    for i, (x, y) in enumerate(((-7.0, 15.0), (-7.0, -20.0), (72.0, 15.0))):
        for z in (324.31, 324.79):
            nt = hex_z(x, y, z, z + 2.4, 5.5)
            test(
                "shell_nut_" + str(i) + "_" + str(z),
                mf.Manifold.batch_hull([nt, nt.translate((18, 0, 0))]),
                t,
            )
        test("roof_bore_" + str(i), cyl((x, y, 322), (x, y, 331), 1.5), t)
    return rows


def xl330_lands(parts):
    """Check S06 bores and adjacent printed seats only, without inferring thread depth."""
    rows = {}
    # Outside face, servo-local X and Y, then inward screw direction in world mm.
    bases = (
        ("U09R", (42.34848925, -2.25, 325.1279766), (-1, 0, 0), (0, 1, 0), (0, 0, -1)),
        ("U10R", (-14.27151075, -2.25, 310.6279766), (0, 0, -1), (0, 1, 0), (1, 0, 0)),
        ("U10R", (44.72848925, 18.65, 314.5279766), (0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    )
    for i, (name, ref, u, v, w) in enumerate(bases):
        part = parts[name]
        e, f, axis = np.array(u), np.array(v), np.array(w)
        for x in (-8, 8):
            for y in (-22.5, 7.5):
                tag = f"H{i}_{x}_{y}"
                base = ref + x * e + y * f
                gauge = cyl(base - 0.05 * axis, base + 3.05 * axis, 1.0)
                cut = gauge ^ part
                if cut.status() != mf.Error.NoError or abs(cut.volume()) > 0.001:
                    raise ValueError("S06 plate obstructs 2 mm gauge at " + tag)
                thickness = []
                for radius in (1.30, 1.95):
                    for a in np.arange(48) * (math.pi / 24) + 0.03:
                        at = base + radius * (math.cos(a) * e + math.sin(a) * f)
                        hits = part.ray_cast(at - 0.1 * axis, at + 3.1 * axis)
                        z = [float(np.dot(hit.position - at, axis)) for hit in hits]
                        if len(z) != 2 or abs(z[0]) > 0.005 or abs(z[1] - 3) > 0.005:
                            raise ValueError("Unexpected S06 plate seat at " + tag)
                        thickness.append(z[1] - z[0])
                rows[tag] = {
                    "part": name,
                    "samples": len(thickness),
                    "min_mm": round(min(thickness), 5),
                    "max_mm": round(max(thickness), 5),
                    "gauge_overlap_mm3": abs(cut.volume()),
                }
    return rows


def generate(source, dest):
    if dest.exists():
        raise FileExistsError("Choose a new empty destination name")
    world = assemble(input_paths(source))
    objects = {}
    exports = {}
    report = {}
    for key, rot in POSES.items():
        data, record, actual = make_stl(world[key], rot, key)
        name = "PA6-CF__1pc__" + key + "_R2_mm.stl"
        objects[key] = actual
        exports[name] = data
        report[key] = record
    out = {
        "scope": "fit trial only, no hardware or load certification",
        "units": "mm",
        "parts": report,
        "probe_overlap_mm3": acceptance(objects),
        "s06_plate_lands": xl330_lands(objects),
    }
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in exports.items():
        (dest / name).write_bytes(data)
    (dest / "report.json").write_text(
        json.dumps(out, indent=2, allow_nan=False), encoding="utf8"
    )
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        checked = generate(args.originals, args.destination)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(
        "Four fit prototypes,",
        len(checked["probe_overlap_mm3"]),
        "local probes,",
        len(checked["s06_plate_lands"]),
        "XL330 rear seats.",
    )
