"""V23.4 R2 equal-length cable mock-up. Coordinates in mm.

This only screens relative geometry of three short cable runs. No joint commands,
hardware access, physical bend-stiffness model, power leads or motion guarantees.
"""

import argparse
import itertools
import json
from pathlib import Path
import numpy as np


# The runs start and end outside the separately checked plug and strain relief.
# Pivots are world coordinates for the nominal zero position, x forward, y left.
PIVOTS = (
    (1, (68.0, 0.0, 197.0)),
    (1, (42.34848925, 0.0, 267.47694656)),
    (2, (42.34848925, -2.25, 302.6279766)),
    (0, (8.22848925, -2.25, 310.6279766)),
    (1, (44.72848925, 41.15, 314.5279766)),
)
GRID = (
    (-8, 0, 8),
    (-10, 0, 10),
    (-15, -7.5, 0, 7.5, 15),
    (-6, -3, 0, 3, 6),
    (0, 9, 18),
)
NAMES = ("D3", "D4", "D5")
PITCH = 0.20
BUNDLE_DIAMETER = 2.60


def frames(angles):
    if len(angles) != 5 or not np.isfinite(angles).all():
        raise ValueError("Expected five finite model-space angles")
    g = [np.eye(4)[:3]]
    for (axis, pivot), a in zip(PIVOTS, angles):
        x, y, z = np.eye(3)[axis]
        c = np.array(pivot)
        w = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        t = np.deg2rad(a)
        r = np.eye(3) + np.sin(t) * w + (1 - np.cos(t)) * (w @ w)
        u = g[-1][:, :3]
        g.append(np.c_[u @ r, u @ (c - r @ c) + g[-1][:, 3]])
    return g


def world(q, g):
    return np.asarray(q) @ g[:, :3].T + g[:, 3]


def length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def fair(controls, trim):
    """Blend consecutive guides using a quadratic arc before resampling."""
    c = [controls[0]]
    for a, b, d in zip(controls, controls[1:], controls[2:]):
        l1 = np.linalg.norm(a - b)
        l2 = np.linalg.norm(b - d)
        if min(l1, l2) < 1e-8:
            raise ValueError("Repeated cable guides")
        r = min(l1 * 0.48, l2 * 0.48, trim)
        x = b + (a - b) * r / l1
        z = b + (d - b) * r / l2
        for t in np.linspace(0, 1, 12):
            c.append(x * (1 - t) ** 2 + 2 * b * t * (1 - t) + z * t * t)
    c.append(controls[-1])
    return np.asarray(c)


def fit(fn, goal, lo, hi):
    """Set the slack control on the increasing branch to conserve run length."""
    if not length(fn(lo)) <= goal <= length(fn(hi)):
        raise ValueError("No bracket for the specified free span")
    for _ in range(25):
        u = (lo + hi) / 2
        if length(fn(u)) < goal:
            lo = u
        else:
            hi = u
    p = fn((lo + hi) / 2)
    if abs(length(p) - goal) > 1.0e-4:
        raise ValueError("Cable length residual")
    return p


def path3(g, delta=0):
    # Share a smooth loop just outboard of the right ear. Shape is illustrative only.
    y = -11.25
    x = 63.90
    z = 321.12797660
    r = x - 58
    curve = fair(
        np.array(
            [
                world(q, g[i])
                for i, q in [
                    (1, (24.61835037, -28.0, 246.01879717)),
                    (1, (24.62, -40.0, 246.02)),
                    (2, (19.0 + delta, -39.0 - 0.23 * delta, 270.0)),
                    (4, (13, -37, 300)),
                    (4, (12, -36, 342)),
                    (4, (44, -36, 343)),
                    (4, (53, -12.0, 344)),
                    (3, (x, -11.25, 342.0)),
                    (3, (x, y, z + r)),
                ]
            ]
        ),
        10.0,
    )
    seg = np.array(
        [
            [58 + r * np.cos(t), y, z + r - r * np.sin(t)]
            for t in np.linspace(0, np.pi / 2, 17)[1:]
        ]
    )
    return np.concatenate([curve, world(seg, g[3])])


def path4(g, h=0):
    coords = [
        (3, (23.6, -26.5, 312.1279766)),
        (3, (23.6, -26.5, 300.0)),
        (4, (8, -30.0 - h, 290.5)),
        (4, (-18.90, -20.0, 290.80)),
        (4, (-19.15, -15.0, 302.50)),
        (4, (-21.5, -11.25, 320.5)),
    ]
    a = fair(np.array([world(q, g[j]) for j, q in coords]), 11.0)
    q = np.array(
        [
            [-16.50 - 5 * np.cos(t), -11.25, 320.50 + 5 * np.sin(t)]
            for t in np.linspace(0, np.arccos(0.10), 15)[1:]
        ]
    )
    q[-1, 2] = 325.5
    return np.concatenate([a, world(q, g[4])])


def path5(g):
    init = np.array(
        [
            [-10.27151, -3.25 - 8 * np.cos(t), 296.5 - 8 * np.sin(t)]
            for t in np.linspace(0, np.pi / 2, 20)[:-1]
        ]
    )
    L = np.array(
        [
            (-10.27151, -3.25, 288.5),
            (-10.0, 15.0, 288.5),
            (8.5, 30.0, 290.0),
            (29.5, 40.0, 288.40),
            (47.72849, 40.0, 288.4),
        ]
    )
    a = np.concatenate([init, fair(L, 12.0)])
    arc = np.array(
        [
            [47.72849 + 6 * np.sin(t), 40.0, 294.4 - 6 * np.cos(t)]
            for t in np.linspace(0, np.pi / 2, 18)[1:]
        ]
    )
    a = np.concatenate([a, arc])
    q = np.array(
        [
            [53.72849, 34 + 6 * np.cos(t), 294.4 + 6 * np.sin(t)]
            for t in np.linspace(0, np.pi / 2, 18)[1:]
        ]
    )
    return world(np.concatenate([a, q]), g[4])


def curve_radius(cur):
    d = np.diff(cur, axis=0)
    f = d[:-1]
    right = d[1:]
    a = np.linalg.norm(f, axis=1)
    b = np.linalg.norm(right, axis=1)
    c = np.linalg.norm(f + right, axis=1)
    return (
        a * b * c / (2 * np.maximum(1e-9, np.linalg.norm(np.cross(f, right), axis=1)))
    )


def segments_at(angles):
    g = frames(angles)
    return (
        fit(lambda u: path3(g, u), 205.0, 0, 42),
        fit(lambda u: path4(g, u), 97.0, -5, 15),
        path5(g),
    )


def resample(path, pitch):
    count = np.maximum(
        1, np.ceil(np.linalg.norm(np.diff(path, axis=0), axis=1) / pitch).astype(int)
    )
    k = np.repeat(np.arange(len(count)), count)
    t = (np.arange(len(k)) - np.repeat(np.cumsum(count) - count, count)) / count[k]
    return np.concatenate([path[k] + np.diff(path, axis=0)[k] * t[:, None], path[-1:]])


def distance(a, b):
    """Nearest sample distance. Subtract full pitch to bound both half-steps."""
    # Avoid the 3-D broadcast array for long curves.
    d = (a[:, 0, None] - b[None, :, 0]) ** 2
    for i in (1, 2):
        d += (a[:, i, None] - b[None, :, i]) ** 2
    return float(np.sqrt(d.min()))


def report():
    sizes = {n: [] for n in NAMES}
    radii = {n: [] for n in NAMES}
    gaps = {a + "-" + b: [] for a, b in itertools.combinations(NAMES, 2)}
    cases = 0
    # N0 rotates all spans together. H2 does not change its socket, on the fixed
    # case. Neither changes cable-to-cable distance. This excludes jaw geometry.
    for a, b, c in itertools.product(*GRID[1:4]):
        angles = (0, a, b, c, 0)
        lines = segments_at(angles)
        samples = []
        for n, path in zip(NAMES, lines):
            samples.append(resample(path, PITCH))
            sizes[n].append(length(path))
            radii[n].append(float(curve_radius(path).min()))
        for i, j in itertools.combinations(range(3), 2):
            value = distance(samples[i], samples[j])
            gaps[NAMES[i] + "-" + NAMES[j]].append((value, [a, b, c]))
        cases += 1
    out = {
        "scope": "Free cable spans only. Excludes rigid parts, connectors, branches and forces.",
        "units": "mm",
        "independent_relative_cases": cases,
        "sample_pitch": PITCH,
        "assumed_diameter": BUNDLE_DIAMETER,
        "span_ranges": {k: [min(v), max(v)] for k, v in sizes.items()},
        "min_local_three_point_radius": {k: min(v) for k, v in radii.items()},
        "pairs": {},
    }
    for k, v in gaps.items():
        d, condition = min(v)
        out["pairs"][k] = {
            "nearest_sample": d,
            "surface_margin_lower_bound_for_polylines": d - BUNDLE_DIAMETER - PITCH,
            "N1_H0_H1_model_angles_deg": condition,
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Choose a destination that does not exist")
    result = report()
    args.destination.mkdir(parents=True, exist_ok=False)
    result["neutral_polylines"] = {
        key: np.round(q, 6).tolist() for key, q in zip(NAMES, segments_at([0] * 5))
    }
    (args.destination / "routes.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    low = min(
        r["surface_margin_lower_bound_for_polylines"] for r in result["pairs"].values()
    )
    print(
        f"{result['independent_relative_cases']} relative states. Inter-cable bound {low:.3f} mm."
    )
    if low <= 0:
        raise SystemExit("Unresolved cable proximity")
