"""Continuous MuJoCo walk. This experiment has no early recovery or hardware output.

Longer trials retain a single m,d pair, including velocities, contact solver
state, simulated time and all sensor history across window boundaries.
"""

from dataclasses import dataclass
import math

import numpy as np

from sim import footprint, plant, stride_fast as engine, stride_routes as routes
from sim import stride_stream as stream, stride_heading as heading


def length(n):
    return 1400 + (heading.cycles(n) - 2) * heading.CYCLE


PROFILES = ("corrected", "straight4", "straight6")


def reference(n, profile="corrected", *, settling=True):
    """Choose a fixed geometry before the run, never from a sensor or case label."""
    if profile not in PROFILES or type(settling) is not bool:
        raise ValueError("unknown cycle geometry")
    tab = routes.plan("s42", 12)
    if not np.array_equal(tab[757:888], tab[888:1019]):
        raise ValueError("no repeatable pair")
    y = np.vstack(
        (tab[:888], np.tile(tab[757:888], (heading.cycles(n) - 2, 1)), tab[888:])
    )
    if profile == "corrected":
        return y
    # Signed offsets are relative counts on model axes. Wrap each cosine
    # across the pair boundary. Round the two pulses separately before adding.
    four = profile == "straight4"
    phase = np.arange(heading.CYCLE)
    trim = np.zeros((heading.CYCLE, 10))
    for axis, center, width, gain in (
        (6, 22, 38, 6),
        (6, 110, 36, -3) if four else (1, 83, 20, -3),
    ):
        k = (phase - center + 65) % heading.CYCLE - 65
        trim[:, axis] += np.where(
            abs(k) <= width, np.rint((1 + np.cos(np.pi * k / width)) * gain * 0.5), 0
        )
    for i in range(heading.cycles(n)):
        at = heading.START + heading.CYCLE * i
        y[at : at + heading.CYCLE] += trim * plant.TICK
    if settling:
        # Terminal trim starts after the last feedback decision. Exclude it
        # from the training intervals which represent steady continued motion.
        for axis, offset, gain in ((2, 54, -2), (8, -10, 2) if four else (3, 6, -4)):
            p = np.zeros(10)
            p[axis] = gain
            routes.plans.g.gm.frozen.pulse(y, len(y) - 360 + offset, 24, p)
    return y


def adjust(table, tick, gain):
    if (
        type(gain) is not int
        or gain not in (1, 2, 3)
        or type(tick) is not int
        or tick < heading.START
        or (tick - heading.START) % heading.CYCLE
        or tick + 120 >= len(table)
    ):
        raise ValueError("invalid phase or amplitude")
    pulse = np.zeros(10)
    pulse[5] = gain
    routes.plans.g.gm.frozen.pulse(table, tick + 90, 30, pulse)


def within_limits(table):
    x = np.rint(table / plant.TICK)
    return bool(
        np.isfinite(x).all()
        and abs(x).max() <= 512
        and abs(np.diff(x, axis=0)).max(initial=0) <= 8
        and abs(np.diff(x, n=2, axis=0)).max(initial=0) <= 3
    )


def schedule(job, size):
    # Extend the transport clock instead of starting its jitter pattern again.
    if type(size) is not int or not 1400 <= size <= 6116:
        raise ValueError("invalid simulation length")
    lag = job.run.case["delay_ms"]
    a = job.jitter
    if (
        type(lag) is not int
        or type(a) is not int
        or not 0 <= a <= min(4, lag, 10 - lag)
    ):
        raise ValueError("need delivery within one tick")
    seq = np.arange(size, dtype=np.int64)
    pattern = np.array([0, 1, -1, 0, 0, 1, 0, -1, -1, 0, 1])[
        (seq // 9 + seq // 37) % 11
    ]
    arrivals = 10 * seq + lag + a * pattern
    if (np.diff(arrivals) <= 0).any():
        raise ValueError("reordered goals")
    return np.searchsorted(2 * arrivals, np.arange(size * 20), side="right").astype(
        np.int32
    )


def options(run, size, start):
    opt = engine.options(run)
    # A full drive reduction remains active throughout the long walk. A
    # short dip and the W28 disturbance occur only once at their original times.
    if opt[7] == 0 and opt[8] == 14000:
        opt[8] = 10 * size
    opt[7:9] -= 10 * start
    if start and opt[0] == 1:
        opt[0] = 0
    return opt


def errors(job, n):
    """Simulate the static estimate followed by one continuous 200 Hz AR stream."""
    c = job.run.case
    sigma, rho = c["noise_dps"], c.get("rho", 0.15)
    main, cal, _ = stream.cases.seeds(c["seed"])
    stats = stream.stationary(stream._draw(cal, sigma, rho, 7000) + c.get("bias", 0), 1)
    size = 2 * length(n)
    v = stream._draw(main, sigma, rho, size) + c.get("bias", 0) + c.get("drift", 0)
    v += np.linspace(0, 1, size)[:, None] * c.get("ramp", 0)
    return v - np.array(stats.bias)


def _ready(channel, j):
    phase = (1, 0, 0, -1, 0, 1, -1)[(j // 3 + j % 2) % 7]
    return j * 5 + channel.receive_ms + phase * channel.wobble + channel.compute_ms


@dataclass
class Run:
    history: np.ndarray
    gyro: np.ndarray
    loads: np.ndarray
    fp: dict
    audit: dict
    commands: np.ndarray
    actions: list
    saturation: int
    stop_s: float | None
    warnings: int
    mass_g: float
    first_sat_ms: float | None


def _twist(raw):
    """Two original contact definitions before display rounding."""
    loads = raw[:, :2]
    rot = raw[:, 2:20].reshape(-1, 2, 3, 3)
    yaw = np.unwrap(np.arctan2(rot[:, :, 1, 0], rot[:, :, 0, 0]), axis=0)
    peaks = [[], []]
    for leg in (0, 1):
        spans = [
            (a, b)
            for a, b in footprint.intervals(
                (raw[:, 26 + leg] <= 0.0015) & (loads[:, leg] > 1)
            )
            if b - a > 60
        ]
        joined = []
        for a, b in spans:
            if joined and a - joined[-1][1] <= 10:
                joined[-1][1] = b
            else:
                joined.append([a, b])
        for values, intervals in zip(peaks, (spans, joined)):
            for a, b in intervals:
                values.append(
                    float(np.abs(np.rad2deg(yaw[a:b, leg] - yaw[a, leg])).max())
                )
    return [max(values, default=None) for values in peaks]


def simulate(
    job,
    n,
    *,
    controller=None,
    noise=None,
    gains=None,
    profile="corrected",
    settling=True,
    transport=None,
    response=None,
    track_contacts=False,
):
    if not settling and (gains is None or job.family != "cal" or n != 40):
        raise ValueError("settling may only be omitted for calibration")
    size = length(n)
    if (
        (controller is None) != (noise is None)
        or controller is not None
        and (
            gains is not None
            or type(controller) is not heading.Heading
            or controller.count != heading.cycles(n)
            or noise.shape != (size * 2, 3)
            or not np.isfinite(noise).all()
        )
    ):
        raise ValueError("invalid simulation policy or gyro error")
    if transport is None:
        order = schedule(job, size)
    else:
        from sim import stride_phase as phase

        if type(transport) is not phase.Transport:
            raise ValueError("expected an offline transport trace")
        order, _ = transport.compile(size)
    if response is not None:
        from sim import stride_response

        if (
            type(response) is not stride_response.Response
            or n != 84
            or profile != "corrected"
            or controller is None
            or controller.model is None
            or transport is None
            or transport.mode != "anchored"
        ):
            raise ValueError("expected a calibrated D1 run and an anchored receiver")
    step = engine.build()
    c = job.run.case
    m = engine.r2_inertia.model(
        job.variant, c.get("delta_g", 0), c.get("trunk_shift_mm", (0, 0, 0))
    )
    engine.validate(m)
    d = engine.mj.MjData(m)
    d.qpos[:] = m.key_qpos[0]
    engine.mj.mj_forward(m, d)
    a = options(job.run, size, 0)
    m.geom_friction[:, 0] = a[1]
    if a[0] == 2:
        m.geom_friction[0, 0] = 0.005
    base = (
        reference(n)
        if profile == "corrected" and settling is True
        else reference(n, profile, settling=settling)
    )
    commands = np.ascontiguousarray(np.vstack((m.key_ctrl[0], base)), dtype=np.float64)
    if gains is not None:
        if len(gains) != heading.cycles(n):
            raise ValueError("incomplete gain sequence")
        for i, gain in enumerate(gains):
            adjust(commands[1:], heading.START + heading.CYCLE * i, gain)
    out = np.zeros((size, 43), dtype=np.float64)
    raw = np.empty((size * 10, 28), dtype=np.float64)
    gyro = np.empty((size * 2, 3), dtype=np.float64)
    first_sat = stop = None
    for start in range(0, size, 1000):
        end = min(start + 1000, size)
        opt = options(job.run, size, start)
        indices = order[start * 20 : end * 20] - np.int32(start)
        if indices.min() < 0 or indices.max() > end - start:
            raise ValueError("invalid kernel offsets")
        args = (
            opt.ctypes.data,
            indices.ctypes.data,
            commands[start:].ctypes.data,
            out[start:].ctypes.data,
            raw[start * 10 :].ctypes.data,
        )
        if start == 0 and step(m._address, d._address, -1, *args):
            raise RuntimeError("cannot initialize kernel")
        # The C window at a chunk boundary already ran mj_forward for the
        # next observation. An additional call would disturb the solver history.
        for local in range(2 * (end - start)):
            i = 2 * start + local
            gyro[i] = np.rad2deg(d.sensordata[:3])
            if controller is not None and i >= 2:
                j = i - 2
                if response is not None and j < stride_response.FINISH:
                    previous = ()
                    if j + 1 == stride_response.MIDDLE:
                        previous = tuple(
                            a.yaw for a in controller.actions[-stride_response.YAW_WINDOW :]
                        )
                    event = response.push(
                        5 * j, gyro[j] + noise[j], _ready(job.channel, j), previous
                    )
                    if event is not None:
                        stride_response.commit(event, commands[1:])
                action = controller.push(
                    5 * j, gyro[j] + noise[j], _ready(job.channel, j)
                )
                if action is not None:
                    if action.tick * 2 != i:
                        raise RuntimeError("unexpected decision tick")
                    adjust(commands[1:], action.tick, action.gain)
            status = step(m._address, d._address, local, *args)
            if status < 0:
                raise RuntimeError(f"kernel error {status}")
            if first_sat is None and out[i // 2, 31]:
                first_sat = float(start * 10 + out[i // 2, 32])
            if status:
                stop = round(float(d.time), 4)
                break
        if stop is not None:
            break
    count = i // 2 + 1
    out, raw = out[:count], raw[: 10 * count - (9 if stop is not None else 0)]
    if (
        not np.isfinite(out).all()
        or not np.isfinite(raw).all()
        or np.any(d.xfrc_applied)
        or np.any(d.qfrc_applied)
    ):
        raise RuntimeError("invalid simulation state")
    loads, fp, audit = engine.measurements(raw)
    audit["exact_twist"] = _twist(raw)
    if track_contacts:
        from sim import stride_contact_events

        audit["contact_events"] = stride_contact_events.measure(raw)
    return Run(
        out,
        gyro[: i + 1],
        loads,
        fp,
        audit,
        commands[1 : count + 1],
        [] if controller is None else list(controller.actions),
        int(out[:, 31].sum()),
        stop,
        int(sum(w.number for w in d.warning)),
        float(1000 * m.body_mass.sum()),
        first_sat,
    )


def reasons(metrics, n):
    """Apply the short-run physical limits without changing its 14 s protocol."""
    v = metrics
    fail = []
    if v["samples"] != length(n) or v["warnings"] != 0 or v["stop_s"] is not None:
        fail.append("incomplete")
    if v["saturation"] != 0:
        fail.append("saturation")
    if v["limits"] is not True:
        fail.append("command")
    if v["sides"] != "RL" * (n // 2):
        fail.append("support_order")
    if len(v["dist"]) != n or any(not math.isfinite(x) or x < 20 for x in v["dist"]):
        fail.append("step_length")
    land = v["land"]
    if (
        len(land) != n
        or not all(type(k) is int and 0 <= k < 10 * length(n) for k in land)
        or not all(1 <= y - x <= 700 for x, y in zip(land, land[1:]))
    ):
        fail.append("interval")
    for key, size, limit in (("twist", 3, 0.5), ("slip", 2, 2.0)):
        if (
            len(v[key]) != size
            or any(x is None or not 0 <= x <= limit for x in v[key])
            or (key == "twist" and v["first_over_ms"] is not None)
        ):
            fail.append(key)
    if not v["within"] and "twist" not in fail and "slip" not in fail:
        fail.append("missing_support")
    if not v["tail"] or v["tail"]["quiet"] is not True:
        fail.append("tail")
    return fail


def _tail(out, loads, yaw, tilt):
    xy = out[-100:, :2]
    feet = loads[-1000:].min(0)
    motion = float(np.linalg.norm(xy - xy[0], axis=1).max() * 1000)
    speed = float(
        np.linalg.norm(np.diff(out[-100:, 27:30], axis=0), axis=1).max() * 100000
    )
    bank = float(np.ptp(tilt[-100:]))
    az = float(np.ptp(yaw[-100:]))
    return dict(
        xy_mm=motion,
        speed_mm_s=speed,
        tilt_deg=bank,
        yaw_deg=az,
        loads_N=feet.tolist(),
        quiet=bool(
            feet.min() > 1 and motion <= 1 and speed <= 5 and bank <= 0.5 and az <= 0.5
        ),
    )


def summarize(run, n):
    out = run.history
    fp, audit = run.fp, run.audit
    filled = audit["filled"]
    w, x, y, z = out[:, 3:7].T
    yaw = np.rad2deg(
        np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    )
    tilt = np.rad2deg(np.arccos(np.clip(out[:, 30], -1, 1)))
    xy = (out[:, :2] - out[0, :2]) * 1000
    result = dict(
        hardware_output=False,
        authorizes_motion=False,
        recovery=False,
        requested=n,
        samples=len(out),
        warnings=run.warnings,
        stop_s=run.stop_s,
        saturation=run.saturation,
        sat_ms=run.first_sat_ms,
        limits=within_limits(run.commands),
        mass_g=run.mass_g,
        torque_Nm=float(out[:, 17:27].max()),
        demand_Nm=float(out[:, 33:].max()),
        tilt_deg=float(tilt.max()),
        dx_mm=float(xy[-1, 0]),
        dy_mm=float(xy[-1, 1]),
        max_abs_y_mm=float(abs(xy[:, 1]).max()),
        yaw_deg=float(yaw[-1]),
        yaw_span_deg=float(np.ptp(yaw)),
        land=[int(x["ms"]) for x in fp["landings"]],
        sides="".join(x["side"] for x in fp["landings"]),
        dist=audit["landing_exact_mm"],
        twist=[*audit["exact_twist"], filled["twist_deg"]],
        slip=[audit["slip_exact_mm"], filled["slip_mm"]],
        within=bool(filled["within"]),
        first_over_ms=fp["first_twist_over_ms"],
        actions=[a._asdict() for a in run.actions],
        tail=_tail(out, run.loads, yaw, tilt)
        if len(out) == length(n) and run.stop_s is None
        else None,
    )
    result["errors"] = reasons(result, n)
    return result
