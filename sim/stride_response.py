"""Gyro-selected corrections for the offline 84-step D1 walk.

Inputs are consecutive gyro values and their timestamps. There is no terrain
selector, actuator setting, contact stream, external ID or hardware interface.
A decision used here is logged before the first affected transmission.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from sim import stride_heading as heading

WAIT = heading.WAIT_MS
CYCLES = 10
LATE_PAIRS = 12
STARTUP = 600
FIRST = heading.START + CYCLES * heading.CYCLE
LAST = heading.START + 37 * heading.CYCLE
MIDDLE = 2 * FIRST - 1
FINISH = 2 * LAST - 1
SIGNALS = (STARTUP, MIDDLE, FINISH)
MOVES = ("launch", "balance", "landing")
HARMONICS = (32, 24)
SIZES = (120, 6 * HARMONICS[0], 6 * HARMONICS[1])
MODEL = "6bca983d2712d3b4f36e290017eaf8d2268d64f33d96c76546572fd054141f35"
# These cutoffs act on model predictions. The physical verdict stays separate.
LIMITS = (0.385, 20.50, 20.50, 21.20)
YAW_WINDOW = 5
YAW_LIMIT = 5.90
YAW_SLOPE = 2.0
OPEN = ((335, 30, 5, 8), (335, 30, 0, -4))
RIGHT = ((5760, 20, 8, 6), (5760, 20, 9, 6), (5808, 26, 8, -2))
LEFT = ((5820, 12, 3, 4), (5820, 12, 4, 4))
BALANCE_LEFT = tuple((k + 90, 30, 0, 1) for k in range(FIRST, LAST + 1, heading.CYCLE))
BALANCE_RIGHT = tuple((k + 67, 32, 5, 2) for k in range(FIRST, LAST + 1, heading.CYCLE))
COMMANDS = {
    "launch": OPEN,
    "balance_left": BALANCE_LEFT,
    "balance_right": BALANCE_RIGHT,
    "right": RIGHT,
    "left": LEFT,
}


def opening(samples):
    """Remove DC and summarize ten consecutive 300 ms intervals."""
    centered = samples - samples.mean(0)
    rows = centered.reshape(10, 60, 3)
    first, second = rows[:, ::2], rows[:, 1::2]
    return np.column_stack((
        rows.mean(axis=1),
        rows.std(axis=1),
        first.mean(axis=1) - second.mean(axis=1),
        np.sqrt(((second - first) ** 2).mean(axis=1)),
    )).reshape(-1)


def spectrum(samples, pairs, harmonics):
    """Average complete 1.31 s pairs and retain phase as well as amplitude."""
    average = samples.reshape(pairs, heading.WINDOW, 3).mean(0)
    centered = average - average.mean(0)
    z = np.fft.rfft(centered, axis=0)[1 : harmonics + 1] / heading.WINDOW
    return np.stack((z.real, z.imag), axis=1).reshape(-1)


def balance(samples):
    return spectrum(samples, CYCLES, HARMONICS[0])


def landing(samples):
    return spectrum(samples, LATE_PAIRS, HARMONICS[1])


@dataclass(frozen=True)
class Estimate:
    bias: float
    coefficient: np.ndarray

    def __call__(self, x):
        return float(self.bias + self.coefficient @ x)


def estimates(path):
    """Read a locally regenerated fit. No coefficients ship with this module."""
    blob = Path(path).read_bytes()
    blob = blob.replace(b"\r\n", b"\n")
    if sha256(blob).hexdigest() != MODEL:
        raise ValueError("gyro predictor checksum mismatch")
    data = json.loads(blob)
    result = {}
    for key, size in zip(MOVES, SIZES, strict=True):
        v = data[key]
        a = np.asarray(v["coefficient"], dtype=float)
        if a.shape != (size,) or not np.isfinite(a).all() or not np.isfinite(v["bias"]):
            raise ValueError("invalid predictor")
        a.flags.writeable = False
        result[key] = Estimate(float(v["bias"]), a)
    return result


def yaw_mean(previous):
    """Use only previously committed estimates from the D1 gyro controller."""
    values = np.asarray(previous, dtype=float)
    if (
        values.shape != (YAW_WINDOW,)
        or not np.isfinite(values).all()
        or (abs(values) > 180).any()
    ):
        raise ValueError("missing or invalid prior headings")
    return float(values.mean())


def choice(stage, values, weights, prior=(), yaw_deg=None):
    """Select one correction or leave the base D1 commands unchanged."""
    if stage not in MOVES:
        raise ValueError("unknown stage")
    score = weights[stage](values)
    if not np.isfinite(score):
        raise ValueError("nonfinite gyro estimate")
    opening_limit, drift_limit, right_limit, left_limit = LIMITS
    selected = None
    if stage == "launch":
        if score >= opening_limit:
            selected = "launch"
    elif stage == "balance":
        if yaw_deg is None or not np.isfinite(yaw_deg):
            raise ValueError("missing prior heading")
        # High positive yaw shortens the forward projection on the left.
        score -= YAW_SLOPE * max(yaw_deg - YAW_LIMIT, 0.0)
        if 17.0 <= score < drift_limit:
            selected = "balance_left" if "launch" in prior else "balance_right"
    elif not {"balance_left", "balance_right"}.intersection(prior):
        # The last predictor was trained on the ordinary periodic reference.
        # A launch trim changes the main terminal exposure to the left foot.
        if "launch" in prior:
            if left_limit <= score < 27.0:
                selected = "left"
        elif 17.0 <= score < right_limit:
            selected = "right"
    return score, selected


# Optional second look at a weak right-foot intervention. A sum of two
# predictions is an empirical consistency check, not a measured stride.
CONFLICT = (19.50, 41.0, 6.0, 0.33)
TAPER = ((5760, 20, 8, 3), (5760, 20, 9, 3))


def keep_terminal(command, score, previous):
    """Decline only a right correction, using the two earlier gyro scores."""
    if command != "right":
        return False
    if (
        len(previous) != 2
        or tuple(p["stage"] for p in previous) != MOVES[:2]
        or any(p["command"] is not None for p in previous)
    ):
        raise ValueError("missing or incompatible history for the right correction")
    first, left = (p["score"] for p in previous)
    if not np.isfinite([score, first, left]).all():
        raise ValueError("nonfinite prior estimate")
    weak, total, slope, origin = CONFLICT
    return bool(
        weak <= score < LIMITS[2]
        and left + score < total + slope * (first - origin)
    )


class Response:
    """Store only the observed windows needed for the three fixed decisions."""

    def __init__(self, weights, *, selective=False, taper=False, follow=False):
        if type(follow) is not bool or (follow and not taper):
            raise ValueError("right compensation after a left trim requires taper")
        self._follow = follow
        if (
            type(selective) is not bool
            or type(taper) is not bool
            or (taper and selective)
        ):
            raise ValueError("invalid terminal mode")
        self._selective = selective
        self._taper = taper
        if set(weights) != set(MOVES):
            raise ValueError("missing predictors")
        for name, size in zip(MOVES, SIZES, strict=True):
            model = weights[name]
            if (
                type(model) is not Estimate
                or model.coefficient.shape != (size,)
                or not np.isfinite(model.coefficient).all()
                or not np.isfinite(model.bias)
            ):
                raise ValueError("invalid predictor")
        self.weights = dict(weights)
        self.decisions = []
        self._received = 0
        self._last = -1
        self._closed = False
        self._opening = np.empty((STARTUP, 3))
        self._periodic = np.empty((heading.WINDOW * CYCLES, 3))
        self._landing = np.empty((heading.WINDOW * LATE_PAIRS, 3))

    def push(self, stamp, gyro, ready, previous=()):
        if self._closed:
            raise ValueError("invalid sensor stream")
        self._closed = True
        z = np.asarray(gyro)
        index = self._received
        if (
            type(stamp) is not int
            or stamp != 5 * index
            or type(ready) is not int
            or not stamp <= ready <= stamp + WAIT
            or ready <= self._last
            or z.shape != (3,)
            or z.dtype.kind not in "fiu"
            or not np.isfinite(z).all()
            or (np.abs(z) > 2000.0).any()
        ):
            raise ValueError("missing, late or invalid gyro input")
        self._last = ready
        self._received += 1
        if index < STARTUP:
            self._opening[index] = z
        if heading.PREFIX <= index < MIDDLE:
            self._periodic[index - heading.PREFIX] = z
        start = FINISH - len(self._landing)
        if start <= index < FINISH:
            self._landing[index - start] = z

        decision = None
        if self._received in SIGNALS:
            stage = MOVES[SIGNALS.index(self._received)]
            if stage == "launch":
                values = opening(self._opening)
            elif stage == "balance":
                values = balance(self._periodic)
            else:
                values = landing(self._landing)
            prior = [item["command"] for item in self.decisions if item["command"]]
            yaw_deg = yaw_mean(previous) if stage == "balance" else None
            score, command = choice(stage, values, self.weights, prior, yaw_deg)
            if (self._selective or self._taper) and keep_terminal(
                command, score, self.decisions
            ):
                command = "taper" if self._taper else None
            decision = dict(
                stage=stage,
                stamp_ms=stamp,
                ready_ms=ready,
                decision_ms=stamp + WAIT,
                values=values.tolist(),
                score=score,
                prior_yaw_deg=yaw_deg,
                command=command,
            )
            # A strong left deficit needs the unmodified right landing.
            if (
                self._follow
                and stage == "landing"
                and prior == ["launch", "balance_left"]
                and self.decisions[1]["score"] >= CONFLICT[0]
            ):
                decision["command"] = "taper"
            self.decisions.append(decision)
        self._closed = False
        return decision


def apply(table, command):
    from sim import stride_distance as d

    if command is None:
        return
    pulses = TAPER if command == "taper" else COMMANDS.get(command)
    if not pulses:
        raise ValueError("unknown reference correction")
    for center, radius, axis, amplitude in pulses:
        delta = np.zeros(10)
        delta[axis] = amplitude
        d.routes.plans.g.gm.frozen.pulse(table, center, radius, delta)


def commit(event, table):
    from sim import stride_distance as d
    from sim import stride_playout as clock

    revised = table.copy()
    apply(revised, event["command"])
    changed = np.flatnonzero((revised != table).any(axis=1))
    requested = event["command"] is not None
    if bool(len(changed)) != requested or not d.within_limits(revised):
        raise ValueError("invalid response")
    if len(changed):
        delta = int(changed[0]) * clock.PERIOD - clock.LEAD - event["decision_ms"]
        if delta <= 0:
            raise ValueError("a target was already sent")
        table[changed] = revised[changed]
        event.update(first_target=int(changed[0]), margin_ms=delta)
    else:
        event.update(first_target=None, margin_ms=None)
