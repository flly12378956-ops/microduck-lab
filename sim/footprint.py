"""Post-run metrics only. These truth signals are not available to the supervisor."""

import numpy as np

# Chassis-local reference points in each foot frame, metres, used by the
# original R15.1 landing-distance measurement. These are not the ankle pivots.
REFERENCE = np.array(
    [
        [0.023738100464479033, 0.00156613773683515, -0.03344328897490351],
        [0.023184710395145552, -0.00175966311295867, -0.03344328518534601],
    ]
)


class Feet:
    def __init__(self, m, pads, n):
        self.ids = np.array([m.body(s + "_4").id for s in ("left", "right")])
        self.points = np.empty((n, 2, 3))
        self.yaw = np.empty((n, 2))
        self.clearance = np.empty((n, 2))
        self.local = []
        for pad in pads:
            mesh = m.geom_dataid[pad]
            j = m.mesh_vertadr[mesh]
            self.local.append(m.mesh_vert[j : j + m.mesh_vertnum[mesh]].astype(float))
        self.pads = pads

    def record(self, d, index):
        # After mj_step, cached transforms still represent the beginning of
        # this 0.5 ms substep. Pair them with that substep's contact forces.
        rotation = d.xmat[self.ids].reshape(2, 3, 3)
        self.points[index] = np.einsum("ijk,ik->ij", rotation, REFERENCE) + d.xpos[self.ids]
        self.yaw[index] = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
        lowest = [
            np.min(v @ d.geom_xmat[g, 6:]) + d.geom_xpos[g, 2] for v, g in zip(self.local, self.pads)
        ]
        self.clearance[index] = np.min(np.array(lowest).reshape(2, 4), axis=1)


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def measure(feet, loads):
    n = len(loads)
    angles = np.unwrap(feet.yaw[:n], axis=0)
    seen = set()
    landings = []
    slip = []
    twist = []
    first = None
    for leg in (0, 1):
        z = feet.clearance[:n, leg]
        force = loads[:, leg]
        for start, end in intervals((z >= 0.002) & (force < 1.0)):
            if end - start < 80:
                continue
            loaded = np.flatnonzero(force[end : min(n, end + 400)] > 1.0)
            if loaded.size:
                k = int(end + loaded[0])
                if (k, leg) not in seen:
                    seen.add((k, leg))
                    stride = 1000 * (feet.points[k, leg, 0] - feet.points[k, 1 - leg, 0])
                    landings.append(dict(ms=k, side="LR"[leg], length_mm=round(float(stride), 5)))
        for a, b in intervals((z <= 0.0015) & (force > 1.0)):
            if b - a - 1 < 60:
                continue
            degrees = np.rad2deg(np.abs(angles[a:b, leg] - angles[a, leg]))
            drift = feet.points[a:b, leg, :2] - feet.points[a, leg, :2]
            twist.append(float(np.max(degrees)))
            slip.append(float(np.linalg.norm(drift, axis=1).max()) * 1000)
            crossed = np.flatnonzero(degrees > 0.5)
            if len(crossed):
                t = int(a + crossed[0])
                first = t if first is None else min(first, t)
    landings.sort(key=lambda item: item["ms"])
    return dict(
        landings=landings,
        peak_slip_mm=round(max(slip), 6) if slip else None,
        peak_twist_deg=round(max(twist), 6) if twist else None,
        twist_screen="unscored" if not twist else "over" if first is not None else "within",
        first_twist_over_ms=first,
    )
