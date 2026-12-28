"""Optional ASA side carriers. Generate without any public or private model files."""

import argparse
from pathlib import Path
import hashlib
import json
import math
import manifold3d as mf

if __package__:
    from .build_service_parts import box, cyl, hex_y, make_stl
else:
    from build_service_parts import box, cyl, hex_y, make_stl


def anchor(right):
    z = 194.495827355
    lo = -1.70 if right else -5
    part = box((-5, 51.75, z), (17, 78, z + 6)) + box(
        (lo, 70, z + 5.9), (17, 75, z + 34)
    )
    # The rear-right column moves 4 mm forward to clear the two Jetson USB-A plugs.
    for x in (lo, 14.95):
        tri = mf.CrossSection([[(62, z + 5.8), (72, z + 5.8), (72, z + 34)]])
        part += tri.extrude(2.05).transform(((0, 0, 1, x), (1, 0, 0, 0), (0, 1, 0, 0)))
    for x in (0, 12):
        part -= cyl((x, 55.75, z - 1), (x, 55.75, z + 7), 1.70)
    for x in (4, 12) if right else (0, 12):
        for h in (205.5, 219.5):
            part -= cyl((x, 69, h), (x, 77, h), 1.70)
            part -= hex_y(x, h, 68.75, 72.7, 5.92)
    return part.mirror((0, 1, 0)) if right else part


def power_dock():
    z0 = 200.495827355
    dock = box((-28, 75, z0), (41, 78, 311))
    # Open the USB cable path all the way to the rear edge, with a 3 mm inside radius.
    cutter = box((-32, 74, 196), (-1.7, 80, 218.50)) + box(
        (-32, 74, 196), (-4.7, 80, 221.50)
    )
    cutter += cyl((-4.7, 74, 218.50), (-4.7, 80, 218.50), 3.0)
    dock -= cutter
    dock += box((-23, 77.9, 221.50), (35, 86, 224.0))
    for x in (-23.5, 34.8):
        dock += box((x - 1, 77.9, 224.0), (x + 1, 86, 280))

    def slot(x, z, w, h):
        return box((x - w / 2, 74, z - h / 2), (x + w / 2, 79, z + h / 2))

    for x in (4.0, 12.0):
        for z in (205.5, 219.5):
            dock -= cyl((x, 74, z), (x, 80, z), 1.70)
    dock -= box((-0.3, 78, 218), (16.3, 87, 224.1))
    for z in (250, 256, 263, 269, 276):
        for x in (-20.0, 32.0):
            dock -= slot(x, z, 3, 4.6)
    # Four isolated bolting pads. Leave clear of the strap paths and vents.
    for i, j in ((-15, 2), (10, 28)):
        for z1, z2 in ((232, 274),):
            dock -= box((i, 74, z1), (j, 79, z2))
    for x in (-9.0, 21.0):
        dock += box((x - 2.5, 75, 230.5), (x + 2.5, 78, 276))
        for z in (237, 269):
            dock += cyl((x, 75, z), (x, 78, z), 4.5)
            dock -= cyl((x, 74, z), (x, 79, z), 1.7)
        dock += box((x - 2, 78, 287), (x + 2, 80, 304))
    for x in (-9.0, 5.0, 11.0, 21.0):
        for z in (283, 307):
            dock -= slot(x, z, 3.6, 2.25)
    for x in (-20.3, 32.3):
        for z in (285.4, 304.3):
            dock += box((x - 1, 78, z), (x + 1, 84, z + 1.3))
    for x, z in ((37, 209), (37, 282), (-24, 302)):
        for zz in (z - 3.5, z + 3.5):
            dock -= slot(x, zz, 3.6, 2.0)
    for x in (-27.0, 38.0):
        dock += box((x, 78, 230), (x + 2, 79.5, 307))
    return dock.mirror((0, 1, 0))


def logic_dock():
    dock = box((-28, 75, 200.495827355), (73, 78, 276))

    def drill(x, z, r):
        return cyl((x, 74, z), (x, 79, z), r)

    def slot(x, z, w, h):
        return box((x - w / 2, 74, z - h / 2), (x + w / 2, 79, z + h / 2))

    for x in (0.0, 12.0):
        for z in (205.5, 219.5):
            dock -= drill(x, z, 1.7)
    for x in (-12.50, 24.50):
        for z in (208.50, 236.50):
            dock -= drill(x, z, 1.2)
    for x in (-9.0, 21.0):
        dock += box((x - 2, 78, 249), (x + 2, 80, 267))
        for z in (245, 271):
            dock -= slot(x, z, 3.6, 2.25)
    for x in (-19.3, 31.3):
        for z in (247.4, 267.3):
            dock += box((x - 1, 78, z), (x + 1, 84, z + 1.3))
    for z in (210, 236):
        dock -= drill(32, z, 1.7)
    for z in (218, 227):
        dock -= drill(37, z, 2.5)
    for x, z in ((-24, 205), (-24, 271), (68, 205)):
        for h in (z - 3.5, z + 3.5):
            dock -= slot(x, h, 3.6, 1.8)
    for x in (-27.0, 70.0):
        dock += box((x, 78, 230), (x + 2, 79.5, 274))
    dock -= box((-6, 74, 228), (18, 79, 232))
    # Cut the unused high corner away from the moving beak.
    cutter = box((37, 74, 249), (75, 84, 280)) + box((43, 74, 243), (75, 84, 280))
    cutter += cyl((43, 74, 249), (43, 84, 249), 6.0)
    dock -= cutter
    return dock


def sensor_saddle():
    plate = box((27, 78, 206), (58, 81, 240)) - box((42, 77, 209), (56, 82, 237))
    for z in (218.0, 227.0):
        plate += box((34, 80, z - 1.5), (42.8, 87, z + 1.5)) + cyl(
            (37, 78, z), (37, 87, z), 3.5
        )
        plate -= cyl((37, 77, z), (37, 89, z), 1.2)
        plate -= (
            mf.Manifold.cylinder(2.0, 4.32 / math.sqrt(3), circular_segments=6)
            .rotate((-90, 0, 0))
            .translate((37, 77.8, z))
        )
    for z in (210, 236):
        plate -= cyl((32, 77, z), (32, 82, z), 1.7)
    return plate


def sensor_tab(z):
    return (
        box((34, 88.6, z - 1.5), (42.8, 91.6, z + 1.5))
        + cyl((37, 88.6, z), (37, 91.6, z), 3.5)
        - cyl((37, 87, z), (37, 93, z), 1.2)
    )


def extra_parts():
    return {
        "E01L": (anchor(False), (0, 0, 0), 1),
        "E01R": (anchor(True), (0, 0, 0), 1),
        "E02": (logic_dock(), (90, 0, 0), 1),
        "E03": (power_dock(), (-90, 0, 0), 1),
        "E04": (sensor_saddle(), (90, 0, 0), 1),
        "E05": (sensor_tab(218.0), (90, 0, 0), 2),
    }


def acceptance(parts):
    """Check the oriented exported parts, not just the parameter sketches."""
    result = {}

    def clear(name, part, probe):
        collision = part ^ probe
        if collision.status() != mf.Error.NoError:
            raise ValueError("Probe failed: " + name)
        result[name] = max(0.0, collision.volume())
        if result[name] > 0.003:
            raise ValueError("Obstructed: " + name)

    for side, s, board in (("L", 1, "E02"), ("R", -1, "E03")):
        support = parts["E01" + side]
        clear("anchor_panel_" + side, support, parts[board])
        for x in (0, 12):
            clear(
                f"base_{side}_{x}",
                support,
                cyl((x, s * 55.75, 192), (x, s * 55.75, 202), 1.5),
            )
        for x in (0, 12) if s == 1 else (4, 12):
            for z in (205.5, 219.5):
                screw = cyl((x, s * 69, z), (x, s * 83, z), 1.5)
                clear(f"join_{side}_{x}_{z}", support + parts[board], screw)
    for z in (210, 236):
        clear(
            f"sensor_plate_{z}",
            parts["E02"] + parts["E04"],
            cyl((32, 73, z), (32, 91, z), 1.5),
        )
    for z in (218, 227):
        tab = parts["E05"].translate((0, 0, z - 218))
        clear(f"tab_{z}", parts["E04"] + tab, cyl((37, 76, z), (37, 96, z), 1.0))
    # A simple reference gauge at the open rear notch. Actual cable heads must be tried.
    for key in ("E03", "E01R"):
        clear("rear_notch_" + key, parts[key], box((-26, -92, 206), (-2.0, -63, 217.9)))
    for x in (-12.5, 24.5):
        for z in (208.5, 236.5):
            clear(f"wave_{x}_{z}", parts["E02"], cyl((x, 72, z), (x, 82, z), 1.0))
    return result


def generate(dest):
    if dest.exists():
        raise FileExistsError("Choose a destination that does not exist")
    files, parts, details = {}, {}, {}
    for key, (obj, rotation, qty) in extra_parts().items():
        data, row, parts[key] = make_stl(obj, rotation, key)
        data = data[:80].replace(b"PA6-CF", b"ASA   ") + data[80:]
        row.update(sha256=hashlib.sha256(data).hexdigest(), quantity=qty)
        files[f"ASA__{qty}pc__{key}_R2_mm.stl"] = data
        details[key] = row
    out = {
        "scope": "Dry fitting only. Check actual connectors and electronics.",
        "units": "mm",
        "parts": details,
        "probe_overlap_mm3": acceptance(parts),
    }
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (dest / name).write_bytes(data)
    (dest / "report.json").write_text(
        json.dumps(out, indent=2, allow_nan=False), encoding="utf8"
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        checked = generate(args.destination)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(
        "Six files for seven optional parts,",
        len(checked["probe_overlap_mm3"]),
        "geometric checks.",
    )
