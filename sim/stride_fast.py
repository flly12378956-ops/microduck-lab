"""Optional CPU kernel for the public pinned F00 simulation. Offline only.

Build our C source in a fresh temporary directory. The calling code controls
only the choice of in-memory motion reference. No external library paths,
arbitrary plugins, device strings or controller code are loaded from a log.
"""

from ctypes import CDLL, c_int, c_void_p
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import mujoco as mj

from sim import footprint, plant, r2_inertia, stride_eval as ev


def schedule(delay, arrivals=None):
    """Last target delivered at each substep. Zero selects the initial key pose."""
    if type(delay) is not int or not 0 <= delay <= 100:
        raise ValueError("invalid delay")
    slots = np.arange(1400) * 10
    t = np.asarray(arrivals if arrivals is not None else slots + delay)
    if (
        t.shape != (1400,)
        or t.dtype.kind != "i"
        or (t < slots).any()
        or (t > slots + 100).any()
        or (np.diff(t) <= 0).any()
    ):
        raise ValueError("invalid target receipt schedule")
    return np.searchsorted(
        t.astype(np.int64) * 2, np.arange(28000), side="right"
    ).astype(np.int32)


def options(run):
    row = run.case
    modes = ("level", "pulse", "strip")
    terrain = row["terrain"]
    mu = row.get("mu", 0.8)
    p = row.get("pulse_mu", 0.619401)
    offset = row.get("pulse_shift_ms", 0)
    if (
        terrain not in modes
        or not 0.15 <= mu <= 1.4
        or not 0.15 <= p <= 1.4
        or type(offset) is not int
        or abs(offset) > 1000
    ):
        raise ValueError("unsupported terrain")
    q = run.drive
    return np.array(
        [modes.index(terrain), mu, p, offset, *q.envelope(), q.start_ms, q.end_ms],
        dtype=np.float64,
    )


def check_trace(x):
    if (
        not isinstance(x, np.ndarray)
        or x.shape != (1400, 3)
        or x.dtype != np.float64
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid simulated gyro error")


@lru_cache(maxsize=1)
def build():
    """Linux opt-in only. A failed compiler or version check never silently changes engines."""
    if sys.platform != "linux" or mj.__version__ != "3.10.0" or not shutil.which("cc"):
        raise RuntimeError("requires Linux, cc, and the pinned MuJoCo wheel")
    home = Path(mj.__file__).resolve().parent
    with TemporaryDirectory(prefix="md-window-") as folder:
        library = Path(folder) / "stride_window.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                "-I",
                str(home / "include"),
                str(Path(__file__).with_name("stride_window.c")),
                str(home / "libmujoco.so.3.10.0"),
                "-o",
                str(library),
            ],
            check=True,
        )
        step = CDLL(str(library)).md_window
        step.argtypes = [c_void_p, c_void_p, c_int] + [c_void_p] * 5
        step.restype = c_int
    return step


def validate(m):
    pads = [m.geom(f"{leg}05_collision_patch_{i}").id for leg in "LR" for i in range(4)]
    feet = [m.body(x + "_4").id for x in ("left", "right")]
    if (
        m.geom("floor").id != 0
        or m.body("trunk").id != 1
        or feet != [6, 11]
        or pads != [16, 17, 18, 19, 30, 31, 32, 33]
        or m.nbody != 12
        or m.ngeom != 36
        or m.opt.timestep != 0.0005
        or (m.nq, m.nv, m.nu) != (17, 16, 10)
    ):
        raise ValueError("incompatible F00 layout")


def measurements(raw):
    loads = raw[:, :2].copy()
    rotation = raw[:, 2:20].reshape(-1, 2, 3, 3)
    feet = SimpleNamespace(
        points=np.einsum("nijk,ik->nij", rotation, footprint.REFERENCE)
        + raw[:, 20:26].reshape(-1, 2, 3),
        yaw=np.arctan2(rotation[:, :, 1, 0], rotation[:, :, 0, 0]),
        clearance=raw[:, 26:28],
    )
    fp = footprint.measure(feet, loads)
    audit = dict(
        previous=ev.g.gm.frozen.strict_yaw(feet, loads),
        filled=ev.g.lab.joined_support(feet, loads),
    )
    # Keep exact landing distances before the display round-off of the old review.
    exact = []
    for event in fp["landings"]:
        k = event["ms"]
        leg = "LR".index(event["side"])
        exact.append(
            float(1000 * (feet.points[k, leg, 0] - feet.points[k, 1 - leg, 0]))
        )
    slips = []
    for leg in range(2):
        for start, end in footprint.intervals(
            (feet.clearance[:, leg] <= 0.0015) & (loads[:, leg] > 1.0)
        ):
            if end - start > 60:
                delta = feet.points[start:end, leg, :2] - feet.points[start, leg, :2]
                slips.append(float(1000 * np.linalg.norm(delta, axis=1).max()))
    audit.update(landing_exact_mm=exact, slip_exact_mm=max(slips, default=None))
    return loads, fp, audit


def rollout(run, policy, trace, half, variant, *, arrivals=None):
    check_trace(trace)
    check_trace(half)
    a = options(run)
    r = run.case
    order = schedule(r["delay_ms"], arrivals)
    step = build()
    m = r2_inertia.model(
        variant, r.get("delta_g", 0), r.get("trunk_shift_mm", (0, 0, 0))
    )
    validate(m)
    d = mj.MjData(m)
    d.qpos[:] = m.key_qpos[0]
    mj.mj_forward(m, d)
    m.geom_friction[:, 0] = a[1]
    if a[0] == 2:
        m.geom_friction[0, 0] = 0.005
    commands = np.zeros((1401, 10))
    commands[0] = m.key_ctrl[0]
    ref = plant.targets(m, "level")
    out = np.zeros((1400, 43))
    raw = np.empty((14000, 28))
    gyro = np.empty((1400, 3))
    sensor = ev.Telemetry(run.drive, half, getattr(policy, "observe_half", None))
    stop = None
    args = (
        a.ctypes.data,
        order.ctypes.data,
        commands.ctypes.data,
        out.ctypes.data,
        raw.ctypes.data,
    )
    if step(m._address, d._address, -1, *args):
        raise RuntimeError("cannot start F00 integration")
    for tick in range(2800):
        k = tick // 2
        reading = np.rad2deg(d.sensordata[:3])
        if tick % 2 == 0:
            gyro[k] = reading + trace[k]
            cmd = np.asarray(policy.tick(k, gyro[k].copy(), ref[k].copy()))
            if cmd.shape != (10,) or not np.isfinite(cmd).all():
                raise ValueError("invalid simulated target")
            commands[k + 1] = cmd
        else:
            sensor.half[k] = reading + half[k]
            sensor.seen += 1
            if sensor.listener is not None:
                sensor.listener(k, sensor.half[k].copy())
        status = step(m._address, d._address, tick, *args)
        if status < 0:
            raise RuntimeError(f"invalid simulation kernel status {status}")
        if status:
            stop = round(float(d.time), 4)
            break
    n = k + 1
    used = 10 * n - (9 if stop is not None else 0)
    out = out[:n]
    raw = raw[:used]
    if (
        not np.isfinite(out).all()
        or not np.isfinite(raw).all()
        or np.any(d.xfrc_applied)
        or np.any(d.qfrc_applied)
    ):
        raise RuntimeError("invalid simulated state")
    sensor.saturated = int(out[:, 31].sum())
    if sensor.saturated:
        sensor.first_sat_ms = float(out[np.flatnonzero(out[:, 31])[0], 32])
    loads, fp, audit = measurements(raw)
    audit.update(demand_Nm=out[:, 33:].max(axis=0).tolist())
    tilt = np.rad2deg(np.arccos(np.clip(out[:, 30], -1, 1)))
    sim = plant.Rollout(
        out[:, :17].copy(),
        gyro[:n],
        loads,
        tilt,
        out[:, 17:27].copy(),
        commands[1 : n + 1].copy(),
        out[:, 27:30].copy(),
        float(m.body_mass.sum()),
        sensor.saturated,
        stop,
        int(sum(w.number for w in d.warning)),
        fp,
    )
    return ev.Evaluation(sim, m, audit, sensor, r["delay_ms"])
