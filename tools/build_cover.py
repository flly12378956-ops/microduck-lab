from pathlib import Path
import argparse
import json
import hashlib
import manifold3d as mf

if __package__:
    from .build_service_parts import box, cyl, decode, make_stl, one_body
else:
    from build_service_parts import box, cyl, decode, make_stl, one_body

HOOD = "C20_ventilated_rear_hood_world.stl"
ORIGINAL = "5b9601de57f98896d0f586a33f1ac018e65489928d8182e998b9a6d147d32598"


def hood_service(base):
    # The upper edge meets two existing ventilation slots. Round the lower corners
    # and keep material above the two M2 screw seats at Z=196.
    def corner(x):
        return cyl((x, -57.0, 203.20), (x, -51.0, 203.20), 3.6)

    opening = box((-71.4, -57.0, 199.60), (-59.4, -51.0, 218.0))
    opening += box((-75.0, -57.0, 203.20), (-55.8, -51.0, 218.0))
    opening += corner(-71.4) + corner(-59.4)
    return one_body(base - opening)


def discover(folder):
    hits = [k for k in folder.rglob("*.stl") if k.name.split("__")[-1] == HOOD]
    if len(hits) != 1:
        raise ValueError("Expected one original C20")
    data = hits[0].read_bytes()
    if hashlib.sha256(data).hexdigest() != ORIGINAL:
        raise ValueError("Unknown revision of C20")
    return decode(data)


def to_world(original):
    return original.rotate((0, 180, 0)).translate((43.0, -55.50, 242.50))


def validate(part, base):
    probes = {}

    def check(key, g):
        overlap = part ^ g
        if overlap.status() != mf.Error.NoError or abs(overlap.volume()) > 0.003:
            raise ValueError("Connector or screw path blocked: " + key)
        probes[key] = abs(overlap.volume())

    check("j16", cyl((-65, -45.6, 207.46), (-65, -132.0, 207.46), 5.75))
    for label, x in (("rear_usb", -28.40), ("front_usb", -11.40)):
        check(label, box((x - 8.0, -132.0, 209.60), (x + 8.0, -45.6, 218.60)))
    for x in (-71.0, -54.0):
        for s in (-1, 1):
            check(f"m2_{x}_{s}", cyl((x, s * 47, 196), (x, s * 112, 196), 1.0))
    keep = box((-90, -70, 190), (-45, 70, 198.60))
    removed = (base - part) ^ keep
    if removed.status() != mf.Error.NoError or removed.volume() > 0.02:
        raise ValueError("Original mount changed")
    return probes


def generate(source, dest):
    if dest.exists():
        raise FileExistsError("Choose a destination that does not exist")
    base = to_world(discover(source))
    data, row, final = make_stl(hood_service(base), (0, 180, 0), "C20S")
    data = data[:80].replace(b"PA6-CF", b"ASA   ") + data[80:]
    row.update(sha256=hashlib.sha256(data).hexdigest(), quantity=1)
    report = {
        "scope": "Optional dry fit, plugs and thermal behaviour must be checked",
        "units": "mm",
        "parts": {"C20S": row},
        "probe_overlap_mm3": validate(final, base),
    }
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "ASA__1pc__C20S_R2_mm.stl").write_bytes(data)
    (dest / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optional C20S vented cover with J16 clearance."
    )
    parser.add_argument("originals", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        out = generate(args.originals, args.destination)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print("One optional cover,", len(out["probe_overlap_mm3"]), "geometric checks.")
