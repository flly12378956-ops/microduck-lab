"""Post-run timing of the support excursions scored by the distance experiment.

Periods and threshold crossings require complete contact histories. They are
available only after the integration and are never inputs to a controller.
"""

import numpy as np

from sim import footprint


def joined(parts):
    combined = []
    for start, stop in parts:
        if combined and start - combined[-1][1] <= 10:
            combined[-1][1] = stop
        else:
            combined.append([start, stop])
    return [(a, b) for a, b in combined if b - a > 60]


def measure(raw):
    """Keep the first violating millisecond under each existing contact definition."""
    rot = raw[:, 2:20].reshape(-1, 2, 3, 3)
    yaw = np.unwrap(np.arctan2(rot[:, :, 1, 0], rot[:, :, 0, 0]), axis=0)
    points = np.einsum("nijk,ik->nij", rot, footprint.REFERENCE)
    points += raw[:, 20:26].reshape(-1, 2, 3)
    crossings = {}
    peaks = {}
    for leg in (0, 1):
        spans = footprint.intervals((raw[:, leg] > 1) & (raw[:, 26 + leg] <= 0.0015))
        long = [(a, b) for a, b in spans if b - a > 60]
        groups = (("raw", long), ("merged", joined(long)), ("filled", joined(spans)))
        for tag, parts in groups:
            for a, b in parts:
                twist = np.abs(np.rad2deg(yaw[a:b, leg] - yaw[a, leg]))
                shift = points[a:b, leg, :2] - points[a, leg, :2]
                slip = np.linalg.norm(shift, axis=1) * 1000
                for name, values, limit in (("twist", twist, 0.50), ("slip", slip, 2)):
                    if name == "slip" and tag == "merged":
                        continue
                    label = tag + "_" + name
                    peak = float(values.max())
                    peaks[label] = max(peaks.get(label, 0.0), peak)
                    if peak > limit:
                        first = int(a + np.flatnonzero(values > limit)[0])
                        if label not in crossings or first < crossings[label]["ms"]:
                            crossings[label] = dict(
                                ms=first, foot="LR"[leg], span=[int(a), int(b)]
                            )
    return dict(peaks=peaks, crossings=crossings)


def earliest(metrics, events):
    """Locate the earliest saturation, contact excursion or short step."""
    choices = []
    if metrics["sat_ms"] is not None:
        choices.append((metrics["sat_ms"], 0, "saturation", None))
    for key, row in events["crossings"].items():
        priority = 1 + ("raw", "merged", "filled").index(key.split("_")[0])
        choices.append((row["ms"], priority, key, row["foot"]))
    for t, side, distance in zip(metrics["land"], metrics["sides"], metrics["dist"]):
        if distance < 20:
            choices.append((t, 4, "short", side))
    if not choices:
        return None
    ms, _, kind, foot = min(choices)
    return dict(ms=ms, kind=kind, foot=foot)
