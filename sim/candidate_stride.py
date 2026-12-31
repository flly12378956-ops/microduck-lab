"""Paired receiver replay followed by independent M20 physics and scoring."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from struct import pack
from unittest.mock import patch

import numpy as np

from sim import candidate_scene as scene
from vision.candidate_watch import CandidateWatch, DEPTH_ERROR
from vision.tag_watch import PREVIEW


def record_packets(h, now, batch):
    """Stable, ordered observation digest. No world variables enter the hash."""
    h.update(pack("<i", now))
    for key in sorted(batch):
        v = batch[key]
        h.update(key.encode("ascii"))
        if key == "gyro":
            for g in v:
                h.update(pack("<ii3d", g.index, g.ready_ms, *g.rate))
            continue
        h.update(pack("<i", v.captured))
        if key == "picture":
            h.update(np.asarray(v.data, dtype="u1").tobytes())
        elif key == "depth":
            h.update(np.asarray(v.data, dtype="<u2").tobytes())
        elif key == "floor":
            h.update(np.asarray(v.ranges_mm, dtype="<u2").tobytes())
        elif key == "scan":
            h.update(pack("<4d", *v.distances, v.error))
        else:
            raise ValueError("unknown channel")


def observe(request, delivered, bias):
    """Only the operator exercise, delivered measurements and calibration.

    Do not infer the requested class from what the scene actually contains.
    """
    if request not in ("follow_person", "approach_parcel"):
        raise ValueError("select the exercise first")
    target = "person" if request == "follow_person" else "parcel"
    observers = {
        k: CandidateWatch(
            target,
            k != "raw",
            scene.CALIBRATION,
            scene.OFFSET,
            bias,
            trend=k == "trend",
        )
        for k in ("raw", "aligned", "trend")
    }
    h = sha256()
    sealed = {}
    for now, batch in delivered:
        record_packets(h, now, batch)
        for key, w in observers.items():
            if key not in sealed and w.tick(now, **batch):
                sealed[key] = h.hexdigest()
        if len(sealed) == len(observers):
            break
    return [(key, w, sealed.get(key, h.hexdigest())) for key, w in observers.items()]


@dataclass
class Motion:
    evaluation: object
    dense: np.ndarray
    summary: dict


class Flights:
    """Offline-only cache of fully integrated trajectories, not a motion interface."""

    def __init__(self, surface, bank=None, augment=None):
        from sim import stride_stream as stream, stride_interrupt as cuts

        if (
            type(surface) is not int
            or not 0 <= surface < 3
            or (bank is None) != (augment is None)
        ):
            raise ValueError(
                "choose one nominal surface and a complete optional calibration"
            )
        self.bank, self.augment = bank, augment
        self.job = list(islice(stream.select("frames"), 3))[surface]
        self.case_id = stream.identity(self.job)
        self.sig = stream.signals(self.job)
        self.arrivals = stream.delivery(self.job)
        if self.job.variant != "r2" or not np.array_equal(
            self.arrivals, np.arange(1400) * 10 + 4
        ):
            raise ValueError("nominal R2 timing required")
        self.flights = {}
        self.checked = {}
        self.base = self._flight(cuts.full(), 12)
        self.control_check(None, self.base)

    def _flight(self, table, n):
        from sim import plant, stride_eval, stride_fast, stride_score as score
        from sim import stride_plans as plans, stride_interrupt as cuts, stride_routes

        job = self.job
        key = plans.digest(table)
        if key in self.flights:
            m = self.flights[key]
            if m.summary["planned"] != n:
                raise ValueError("ambiguous landing count")
            return m
        e = stride_fast.rollout(
            job.run,
            score.Fixed(table),
            self.sig.even,
            self.sig.odd,
            job.variant,
            arrivals=self.arrivals,
        )
        if (
            e.sim.stop_time is not None
            or e.sim.warnings
            or not np.array_equal(e.sim.controls, table)
        ):
            raise ValueError("incomplete physical reference")
        # The independent Python pass saves every integrated sample, including
        # the terminal 9.5 ms beyond the usual 100 Hz last observation.
        backend = plant.mj
        poses = [e.model.key_qpos[0].copy()]

        class Record:
            def __getattr__(self, attr):
                return getattr(backend, attr)

            def mj_step(self, model, data):
                backend.mj_step(model, data)
                poses.append(data.qpos.copy())

        with patch.object(plant, "mj", Record()):
            alt = stride_eval.rollout(
                job.run, score.Fixed(table), self.sig.even, self.sig.odd, job.variant
            )
        q = np.asarray(poses)
        if (
            q.shape != (28001, 17)
            or not np.isfinite(q).all()
            or not np.array_equal(q[1::20], e.sim.qpos)
            or not np.array_equal(e.readings(), alt.readings())
            or not np.array_equal(e.sim.controls, alt.sim.controls)
            or e.sim.saturated != alt.sim.saturated
            or e.sim.footprint != alt.sim.footprint
        ):
            raise ValueError("independent physical replay disagrees")
        first, sent = plans.first(table, cuts.full())
        change = int(self.arrivals[sent // 10]) if sent is not None else None
        stats = score.motion(e, n)
        steps, slip = e.audit["landing_exact_mm"], e.audit["slip_exact_mm"]
        faults = list(stats["duration_reasons"]) + stride_routes.exact_errors(
            steps, slip, n
        )
        if n == 0 and score.hold_minimum(e.sim.loads, change) <= 1:
            faults.append("unloaded_hold")
        twist = max(
            stats["peak_twist_deg"],
            stats["joined_twist_deg"],
            stats["filled"]["twist_deg"],
        )
        summary = dict(
            planned=n,
            table_sha=key,
            pose_sha=plans.digest(q),
            errors=sorted(set(faults)),
            saturation=e.sim.saturated,
            first_change_ms=first,
            first_integer_ms=sent,
            effective_ms=change,
            slip_mm=max(slip, stats["peak_slip_mm"], stats["filled"]["slip_mm"]),
            twist_deg=twist,
            steps_mm=steps,
            intervals_ms=stats["intervals_ms"],
            landings_ms=[z["ms"] for z in e.sim.footprint["landings"]],
            quiet=stats["rest_tail"]["quiet_diagnostic"],
            duration_ms=14000,
        )
        m = Motion(e, q, summary)
        self.flights[key] = m
        return m

    def control_check(self, t, m):
        """Optional exact test against the original streaming M20 controller."""
        if self.bank is None:
            return None
        if t not in self.checked:
            from sim import stride_look, stride_plans

            ctl, metrics, result = stride_look.physical(
                self.job, self.bank, self.augment, t, reactive=True, rear=False
            )
            e = m.evaluation
            match = (
                np.array_equal(ctl.sim.controls, e.sim.controls)
                and np.array_equal(ctl.sim.qpos, e.sim.qpos)
                and np.array_equal(ctl.readings(), e.readings())
                and np.array_equal(ctl.sim.loads, e.sim.loads)
                and ctl.sim.saturated == e.sim.saturated
                and ctl.sim.footprint == e.sim.footprint
                and m.summary["first_change_ms"] == metrics["first_float_goal_ms"]
            )
            self.checked[t] = dict(
                matches=match,
                table_sha=stride_plans.digest(ctl.sim.controls),
                reason=metrics["switch"]["reason"],
                outcome=result["outcome"],
                errors=list(result["errors"]),
            )
        return self.checked[t]

    def after(self, request_ms):
        """Only the receipt tick can choose a branch. Check the complete shared prefix."""
        from sim import stride_interrupt as cuts, stride_look

        if request_ms is None:
            return self.base, self.control_check(None, self.base)
        if (
            type(request_ms) is not int
            or request_ms % 10
            or not 0 <= request_ms < 14000
        ):
            raise ValueError("expected an alert on the receiver clock")
        n, table = cuts.choice(request_ms // 10, rear=False)
        if table is None:
            return self.base, self.control_check(request_ms, self.base)
        active = self._flight(table, n)
        first = active.summary["first_change_ms"]
        sent = active.summary["first_integer_ms"]
        if first is None or first < request_ms + 20 or sent is None or sent < first:
            raise ValueError("invalid return deadline")
        stride_look.check_prefix(self.base.evaluation, active.evaluation, first)
        end = 2 * active.summary["effective_ms"] + 1
        if not np.array_equal(self.base.dense[:end], active.dense[:end]):
            raise ValueError("physical divergence before first applied change")
        return active, self.control_check(request_ms, active)


def forward(q):
    w, x, y, z = q[:, 3:7].T
    return np.column_stack(
        (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    )


def _depth(src, q, t):
    x, y = src.path(t)
    target = np.column_stack((x, y, np.full(len(t), 0.335)))
    return np.einsum("ij,ij->i", target - q[:, :3], forward(q)) - scene.OFFSET[0]


def distances(src, q, samples):
    """Evaluation only, including the terminal half-millisecond interval."""
    if q.shape != (28001, 17):
        raise ValueError("full 14 s trace required")
    t = np.arange(len(q)) * 0.5
    z = _depth(src, q, t)
    error = None
    if samples:
        stamps = np.array([s[0] for s in samples], dtype=int)
        nodes = q[np.maximum(0, 2 * stamps + 1)]
        observed = np.array([s[-1] for s in samples])
        error = float(np.max(np.abs(observed - _depth(src, nodes, stamps))) * 1000)
    gap = None
    box = src.obstacle(14000)
    if box is not None:
        axis = forward(q)[:, :2]
        u, v = (axis / np.linalg.norm(axis, axis=1)[:, None]).T
        dx = box.near + box.depth / 2 - q[:, 0]
        dy = box.left - box.width / 2 - q[:, 1]
        # Project all four corners on the two horizontal body axes.
        near = dx * u + dy * v - (abs(u) * box.depth + abs(v) * box.width) / 2
        side = abs(-dx * v + dy * u) - (abs(v) * box.depth + abs(u) * box.width) / 2
        relevant = (t >= src.onset) & (side <= 0.100)
        if np.any(relevant):
            gap = float((np.min(near[relevant]) - 0.160) * 1000)
    return dict(
        start_mm=float(z[0] * 1000),
        minimum_mm=float(z.min() * 1000),
        final_mm=float(z[-1] * 1000),
        depth_error_mm=error,
        front_gap_mm=gap,
    )


def overrun(q, t, summary):
    """Distance from receipt, not from the first different target."""
    if t is None:
        return None
    i = 2 * t
    xy = q[i:, :2] * 1000
    delta = xy - xy[0]
    motion = np.linalg.norm(delta, axis=1)
    u = forward(q[i : i + 1])[0, :2]
    u = u / np.linalg.norm(u)
    after = [k for k in summary["landings_ms"] if k >= t]
    first = summary["effective_ms"]
    return dict(
        wait_ms=None if first is None else first - t,
        more_landings=len(after),
        last_landing_delay_ms=after[-1] - t if after else None,
        max_planar_mm=float(motion.max()),
        peak_at_ms=float(motion.argmax() * 0.5 + t),
        max_forward_mm=float((delta @ u).max()),
        end_planar_mm=float(motion[-1]),
    )


def event_timing(src, request, q, effective):
    """Evaluate the onset only after choosing the actual path."""
    if src.name in ("follow", "parcel", "close_parcel") or src.onset < 0:
        return None
    i = 2 * src.onset
    delta = q[i:, :2] - q[i, :2]
    return dict(
        onset_ms=src.onset,
        relative_veto_ms=None if request is None else request - src.onset,
        relative_effect_ms=None if effective is None else effective - src.onset,
        max_planar_mm=float(np.linalg.norm(delta, axis=1).max() * 1000),
    )


def replay(flights, src, exercise):
    """Sensor-only prefix followed by a selected branch, then scoring with the world."""
    base = flights.base.evaluation
    packets = scene.delivered(
        src, base.model.key_qpos[0], base.sim.qpos, base.readings(), flights.sig.channel
    )
    records = observe(exercise, packets, flights.sig.stats.bias)
    results = []
    for method, w, obs_sha in records:
        if w.when is None and w.now != PREVIEW + 13990:
            raise ValueError("truncated receiver horizon")
        at = None if w.when is None else w.when - PREVIEW
        request = at if w.started else None
        sense = dict(
            started=w.started,
            reason=w.fault,
            veto_ms=at,
            request_ms=request,
            paired=w.paired,
            gyro_used=w.view.used,
            peak_raw_x=w.raw_peak,
            peak_used_x=w.used_peak,
            observed_sha=obs_sha,
            last_capture_ms=w.samples[-1][0] if w.samples else None,
            max_pair_age_ms=max((b - a for a, b, *_ in w.samples), default=None),
            last_image_ms=w.times.get("image", -1) - PREVIEW
            if "image" in w.times
            else None,
            last_depth_ms=w.times.get("depth", -1) - PREVIEW
            if "depth" in w.times
            else None,
        )
        row = dict(
            exercise=exercise,
            method=method,
            surface=flights.job.run.case["terrain"],
            condition=flights.case_id,
            sense=sense,
            motion=None,
            distances=None,
            post=None,
            controller=None,
            event=None,
            response="denied",
            issues=[],
            hardware_output=False,
            authorizes_motion=False,
        )
        if w.started:
            active, ctl = flights.after(request)
            s = active.summary
            path = active.dense
            d = distances(src, path, w.samples)
            n = s["planned"]
            outcome = (
                "hold"
                if n == 0
                else "short"
                if n < 12
                else "late"
                if request is not None
                else "complete"
            )
            issues = list(s["errors"])
            if d["minimum_mm"] < 450:
                issues.append("standoff")
            if d["front_gap_mm"] is not None and d["front_gap_mm"] <= 0:
                issues.append("front_screen")
            if d["depth_error_mm"] is None or d["depth_error_mm"] > 1000 * DEPTH_ERROR:
                issues.append("depth_bound")
            if outcome == "late":
                issues.append("unhandled_request")
            if ctl is not None:
                if not ctl["matches"] or not flights.checked[None]["matches"]:
                    issues.append("closed_loop_differs")
                issues.extend(ctl["errors"])
            row.update(
                motion=s,
                distances=d,
                post=overrun(path, request, s),
                controller=ctl,
                event=event_timing(src, request, path, s["effective_ms"]),
                response=outcome,
                issues=sorted(set(issues)),
            )
        results.append(row)
    return results
