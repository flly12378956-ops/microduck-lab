"""J5 is an offline *fixed* R2 motion. It cannot stop in response to an event."""

from functools import lru_cache

import numpy as np
from sim import plant, stride_effort_mild, stride_plans as plans


@lru_cache(maxsize=2)
def table(profile):
    if profile not in ("j4", "j5"):
        raise ValueError("preselect J4 or J5")
    previous = stride_effort_mild.reference("j4")
    if (
        plans.digest(previous)
        != "2519ea788330b8678df008896262a2304e77b95214f6384573f523ba58429214"
    ):
        raise ValueError("unknown J4 reference")
    if profile == "j4":
        return previous
    w = previous.copy()
    w[514:517, 5] += plant.TICK * np.array([-1, -2, -1])
    w[907:912, 0] += plant.TICK * np.array([-1, -1, 0, 1, 1])
    return plans.check(w)
