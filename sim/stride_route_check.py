"""Experimental R2 route choice at 4.33 s using released gyro data only.

M31 remains the independent conservative reference. For two specific forward
extrapolation flags, M32 can select the sustained pitch profile in a narrower
part of its calibration domain. Never override a stop already requested, a
missing history check, a streak or an earlier veto. No physical bus access.
"""

import math

from sim import (
    stride_caution as bound,
    stride_takeoff as launch,
    stride_pitch_hold as hold,
)

ADVISORIES = (bound.FRONT, launch.RETURN)


def permit(*, mass, x, y, support, prior):
    """Inputs are estimates and residuals, never test labels or true state."""
    if not all(
        type(v) in (float, int) and math.isfinite(v)
        for v in (mass, x, y, support, prior)
    ):
        raise ValueError("invalid fit diagnostics")
    if min(support, prior) < 0:
        raise ValueError("invalid history residual")
    return (
        0 < mass <= 50
        and 0 < x <= 0.72
        and abs(y) <= 0.60
        and support <= 0.20
        and prior <= 0.20
        and (bound.forward(mass, x) or launch.warning(mass, x))
    )


def qualification(reason, estimated, forward, checks):
    mass, y = estimated
    expect = (
        bound.FRONT
        if bound.forward(mass, forward)
        else (launch.RETURN if launch.warning(mass, forward) else None)
    )
    if reason not in ADVISORIES or reason != expect:
        raise ValueError("inconsistent forward advisory")
    prior = [v["dps"] for v in checks if v["at"] == 433 and v["source"] == "prior_80"]
    if len(prior) > 1:
        raise ValueError("duplicate history check")
    support = bound.at_support(checks)
    ok = bool(prior) and permit(
        mass=mass, x=forward, y=y, support=support, prior=prior[0]
    )
    return dict(
        reason=reason,
        decision_ms=4330,
        evidence_ms=4320,
        approved=ok,
        support=support,
        prior=prior[0] if prior else None,
    )


class M32(hold.M31):
    def __init__(self, *args, **kwargs):
        self.qualification = None
        super().__init__(*args, **kwargs)

    def _gates(self, k):
        reason = super()._gates(k)
        if reason not in ADVISORIES:
            return reason
        if (
            k != 433
            or self.seen < 865
            or self.qualification is not None
            or self.selected is not hold.full()
            or self.walk is not hold.full()
        ):
            raise ValueError("missing prefix, wrong profile or repeated route choice")
        self.qualification = qualification(
            reason, self.estimated, self.longitudinal, self.audit
        )
        return None if self.qualification["approved"] else reason

    def status(self):
        return dict(super().status(), qualification=self.qualification)
