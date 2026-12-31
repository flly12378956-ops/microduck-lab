"""Causal prefix replay of a synthetic camera and a sector sensor.

The free simulated trajectory builds pixels only up to the first veto.
Reintegrate the selected branch from time zero and verify that prefix. A
missed deadline remains a failure even if the body later stays upright.
"""

from hashlib import sha256
import numpy as np

from sim import stride_brake, stride_dispatch, stride_stream, stride_fast, stride_plans
from tools import stream_trial
from vision.tag_watch import PREVIEW, Watch
from vision.inertial_view import Alignment
from sim.sightline import OFFSET


def inspect(
    scene,
    camera,
    initial,
    poses,
    *,
    frame_delay=35,
    scan_delay=15,
    scan_period=20,
    inertial=None,
    closing=False,
):
    """20 Hz exposures, separately delayed scans and a 100 Hz receiver."""
    if any(type(x) is not int or not 1 <= x <= 39 for x in (frame_delay, scan_delay)):
        raise ValueError("need integer 1..39 ms synthetic link delays")
    if type(scan_period) is not int or scan_period not in (20, 50):
        raise ValueError("supported scan periods: 20, 50 ms")
    watch = Watch(scene.target, closing=closing)
    aligned = None
    if inertial is not None:
        readings, channel, bias = inertial
        aligned = Alignment(camera.calibration, OFFSET, bias)
    selected_peak = 0.0
    pending_frames = {}
    pending_scans = {}
    last = None
    image_hash = sha256()
    issued = received = reads = 0
    worst_error = 0.0
    peak_x = 0.0
    last_capture = None
    start = False
    for now in range(0, PREVIEW + len(poses) * 10, 10):
        ms = now - PREVIEW
        if now % 50 == 0:
            # Native sample k is recorded at 10*k+0.5 ms. Store the floor
            # as capture time and never deliver before the next tick.
            pose = initial if ms < 0 else poses[ms // 10]
            if scene.name != "frozen_image" or ms < 5300:
                image = camera.expose(pose, scene, ms)
                image_hash.update(image.tobytes())
                last = camera.read(now, image, scene.target)
                if last.z is not None:
                    # Evaluation only. Never feed the simulated depth to Watch.
                    true_z = camera.project(pose, [scene.tag(ms)])[0, 2]
                    worst_error = max(worst_error, abs(float(true_z) - last.z))
                    peak_x = max(peak_x, abs(last.x))
                    reads += 1
            pending_frames[now + (frame_delay // 10 + 1) * 10] = last
            issued += 1
        if now % scan_period == 0:
            pose = initial if ms < 0 else poses[ms // 10]
            scan = scene.scan(now, pose, ms)
            if scan is not None:
                pending_scans[now + (scan_delay // 10 + 1) * 10] = scan
        frame = pending_frames.pop(now, None)
        if frame is not None:
            received += 1
            last_capture = frame.captured - PREVIEW
        if aligned is not None:
            try:
                if frame is not None and frame.captured > aligned.last:
                    if last_capture >= 0:
                        for i in range(aligned.used, last_capture // 5):
                            ready = channel.ready(i)
                            if ready > ms or i >= len(readings):
                                raise ValueError("unavailable gyro")
                            aligned.push(i, ready, ms, readings[i])
                    frame = aligned.apply(frame, now)
                if now == PREVIEW:
                    aligned.lock()
            except ValueError:
                watch.deny_alignment(now)
                break
        if frame is not None and frame.x is not None:
            selected_peak = max(selected_peak, abs(frame.x))
        watch.tick(now, frame, pending_scans.pop(now, None))
        if now == PREVIEW:
            start = watch.observing
        if watch.fault:
            break
    return dict(
        start=start,
        veto=watch.fault,
        request_ms=watch.when - PREVIEW if start and watch.fault else None,
        issued_frames=issued,
        received_frames=received,
        in_flight=len(pending_frames),
        depth_reads=reads,
        last_frame_ms=last_capture,
        max_depth_error_mm=1000 * worst_error,
        peak_abs_x=peak_x,
        peak_selected_x=selected_peak,
        inertial=aligned is not None,
        aligned_samples=aligned.used if aligned is not None else 0,
        aim_rad=None if aligned is None or aligned.locked is None else aligned.aim,
        rotation_rad=None if aligned is None else aligned.peak_rotation,
        captured_sha=image_hash.hexdigest(),
    )


def check_prefix(old, new, limit_ms):
    if type(limit_ms) is not int or not 0 <= limit_ms <= 14000 or limit_ms % 10:
        raise ValueError("invalid fork")
    n = limit_ms // 10
    for a, b in [(old.sensor.half, new.sensor.half)] + [
        (getattr(old.sim, key), getattr(new.sim, key))
        for key in ("qpos", "controls", "gyro")
    ]:
        if min(len(a), len(b)) < n or not np.array_equal(a[:n], b[:n]):
            raise ValueError("divergence before the first changed command")


class Interrupted(stride_brake.M20):
    """A one-shot synthetic stop request cannot replace an earlier IMU alert."""

    def receive_stop(self, k):
        if type(k) is not int or k != self.issued:
            raise ValueError("expected the current decision")
        if self.trigger is None:
            self._trip(k, "visual_stop")


class Reactive(Interrupted):
    """Extended returns for external stops only. Keep every IMU reaction."""

    def __init__(self, *args, rear=False, **kwargs):
        if type(rear) is not bool:
            raise ValueError("rear clearance must be declared")
        self.rear = rear
        super().__init__(*args, **kwargs)

    def _choice(self, k):
        if getattr(self, "reason", None) == "visual_stop":
            from sim import stride_interrupt

            return stride_interrupt.choice(k, rear=self.rear)
        return super()._choice(k)


class DueRequest(stride_dispatch.Queue):
    """Simulator-side transport. Only the tick of receipt notifies the policy."""

    def __init__(self, policy, channel, request_ms):
        super().__init__(policy, channel)
        if request_ms is not None and (
            type(request_ms) is not int
            or not 0 <= request_ms < 14000
            or request_ms % 10
        ):
            raise ValueError("invalid request")
        self.request = request_ms

    def tick(self, k, gyro, nominal):
        if type(k) is not int:
            raise ValueError("invalid tick")
        self._put(2 * k, gyro)
        if k * 10 == self.request:
            self._policy.receive_stop(k)
        return self._policy.decide(k)


def physical(job, bank, extra, request_ms=None, *, reactive=False, rear=False):
    """Roll out one M20 reference or one camera-interrupted return from rest."""
    signals = stride_stream.signals(job)
    arrivals = stride_stream.delivery(job)
    fits, second, prefix = stream_trial.learn(bank, extra, "m18")
    prior, forward = stream_trial.local_prior(bank, extra, "m18")
    if type(reactive) is not bool or type(rear) is not bool or (rear and not reactive):
        raise ValueError("inconsistent experimental flags")
    cls = Reactive if reactive else Interrupted
    control = cls(
        fits,
        signals.stats,
        second=second,
        prefix=prefix,
        assessor=stream_trial.assessor(bank, "m18"),
        prior=prior,
        forward=forward,
        **({"rear": rear} if reactive else {}),
    )
    queue = DueRequest(control, signals.channel, request_ms)
    e = stride_fast.rollout(
        job.run, queue, signals.even, signals.odd, job.variant, arrivals=arrivals
    )
    if e.sim.stop_time is None:
        queue.finish()
    metrics, result = stream_trial.measure(e, queue, arrivals, True, "m18")
    return e, metrics, result


def outcome(
    scene,
    camera,
    job,
    bank,
    extra,
    reference,
    *,
    frame_delay=35,
    scan_delay=15,
    scan_period=20,
    stabilize=False,
    reactive=False,
    rear=False,
):
    if any(type(f) is not bool for f in (stabilize, reactive, rear)) or (
        rear and not reactive
    ):
        raise ValueError("invalid observation mode")
    base, v0, summary0 = reference
    initial = base.model.key_qpos[0]
    inertial = None
    if stabilize:
        values = stride_stream.signals(job)
        inertial = (base.readings(), values.channel, values.stats.bias)
    flow = inspect(
        scene,
        camera,
        initial,
        base.sim.qpos,
        frame_delay=frame_delay,
        scan_delay=scan_delay,
        scan_period=scan_period,
        inertial=inertial,
        closing=reactive,
    )
    row = dict(
        scene=scene.name,
        seed=scene.seed,
        frame=[camera.w, camera.h],
        surface=job.run.case["terrain"],
        id=stride_stream.identity(job),
        perception=flow,
        reference=summary0,
        hardware_output=False,
        authorizes_motion=False,
        real_gait_verified=False,
        reactive=reactive,
        rear_free_assumed=rear,
    )
    if not flow["start"]:
        return dict(row, outcome="denied", replay=None)
    t = flow["request_ms"]
    if t is None:
        active, v, summary = reference
    else:
        active, v, summary = physical(job, bank, extra, t, reactive=reactive, rear=rear)
        fork = v["first_float_goal_ms"]
        # If the IMU has already selected an ending, the two runs must remain identical.
        limit = (
            fork
            if v["switch"]["reason"] == "visual_stop" and fork is not None
            else 10 * len(base.sim.controls)
        )
        if limit < t:
            raise ValueError("future observation")
        check_prefix(base, active, limit)
    q = active.sim.qpos
    clearance = [
        d for k, p in enumerate(q) if (d := scene.clearance(p, k * 10)) is not None
    ]
    camera_z = [
        float(camera.project(p, [scene.tag(k * 10)])[0, 2]) for k, p in enumerate(q)
    ]
    issues = list(summary["errors"])
    if flow["max_depth_error_mm"] > 35:
        issues.append("depth_bound")
    if clearance and min(clearance) <= 0:
        issues.append("front_envelope")
    if min(camera_z) < 0.45:
        issues.append("standoff")
    if t is not None and summary["outcome"] == "complete":
        issues.append("unhandled_request")
    overrun = None
    if t is not None:
        xy = q[t // 10 :, :2]
        if len(xy):
            overrun = float(np.linalg.norm(xy - xy[0], axis=1).max() * 1000)
    return dict(
        row,
        outcome="failed" if issues else summary["outcome"],
        replay=dict(
            result=summary,
            alert=v["switch"]["reason"],
            issues=sorted(set(issues)),
            minimum_box_gap_mm=1000 * min(clearance) if clearance else None,
            start_tag_z_mm=1000 * camera_z[0],
            final_tag_z_mm=1000 * camera_z[-1],
            min_tag_z_mm=1000 * min(camera_z),
            after_veto_mm=overrun,
            first_applied_ms=v["first_applied_ms"],
            minimum_hold_N=v["after_hold_min_N"],
            max_abs_motor_Nm=v["peak_abs_motor_Nm"],
            after_veto_landings=None
            if t is None
            else sum(x["ms"] >= t for x in v["landings"]),
            ground_mm=float((q[-1, 0] - initial[0]) * 1000),
            steps_mm=v["landing_exact_mm"],
            longest_gap_ms=max(v["intervals_ms"], default=None),
            saturation=v["saturation_substeps"],
            twist_deg=max(
                v["peak_twist_deg"], v["joined_twist_deg"], v["filled"]["twist_deg"]
            ),
            slip_mm=v["slip_exact_mm"],
            commands_sha=stride_plans.digest(active.sim.controls),
        ),
    )
