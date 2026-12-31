"""Independent, fixed active relief on the simulated M17B count table."""

import numpy as np
from sim import plant, stride_plans as plans, stride_routes as routes
from sim.stride_margin import M17B

RELIEF = (
    (363, 4, (-1, -1)),
    (472, 4, (1, 0, -1)),
    (476, 1, (1, -1)),
    (508, 4, (1, 1, 1)),
    (516, 2, (1, 0, -1)),
    (536, 9, (-1,)),
    (550, 9, (-1,)),
    (555, 9, (-1,)),
    (606, 4, (-1,)),
    (614, 4, (1,)),
    (622, 2, (-1,)),
    (626, 2, (-1, -1, -1)),
    (679, 5, (1,), 6),
    (753, 3, (1, 1, 1, 1)),
    (941, 9, (1, -1)),
    (1072, 7, (-1,)),
    (1078, 7, (-1,)),
    (684, 6, (-1, -1), 6),
    (976, 5, (-1, -1, 1, 1)),
    (513, 3, (1, 1, 1, 1, 1, 1), 3),
)
END = {n: k + 2 for k, n in routes.DEADLINES if n}
END[12] = 1400


def motion(n):
    """Apply the same pulse at any fork that has not yet left this path."""
    y = routes.plan("m17b", n).copy()
    for t, axis, values, *only in RELIEF:
        if (not only and t < END[n]) or only == [n]:
            y[t : t + len(values), axis] += np.asarray(values) * plant.TICK
    return plans.check(y)


class M18(M17B):
    """Same causal policy and limits, only the fits and joint trajectories differ."""

    route = "m18"
