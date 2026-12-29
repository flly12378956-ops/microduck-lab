"""Offline fixed-head R2 inertial hypotheses, from the public F00 dynamics.

The variants are simulation assumptions. See docs/r2-inertia.md for the
component budget, coordinate frames, density sensitivity and limitations.
"""

import hashlib
from numbers import Real
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import plant


SOURCE_SHA256 = "58882fcc1d9d50b1ba8a4cc0fbf0efa937ea95cb87551d73341406628e0ddafc"

# Fixed-head trunk mass (kg), center in the trunk frame (mm), then inertia
# about that center in body axes (kg m²). MuJoCo order is xx yy zz xy xz yz.
# Preserve the same floats for every run, including the reference bank.
_R2 = {
    "r2_low": (
        1.5932431515767767,
        (26.870171954814797, -3.1589647230343947, 16.66627531597959),
        (
            0.007851685739407815, 0.011817669784052538, 0.009354374827324716,
            -0.00016487396218850235, -0.0013725247104892926, 0.00038834051363538513,
        ),
    ),
    "r2": (
        1.6198695231836415,
        (25.955928948592785, -3.1004463731608682, 16.355669964621057),
        (
            0.007957691312692491, 0.012026321205620132, 0.009522426088805911,
            -0.00016064683640143825, -0.0014346564902699727, 0.00038994177740443584,
        ),
    ),
    "r2_high": (
        1.6553713519927944,
        (24.782688550066972, -3.025350264512029, 15.957072716698974),
        (
            0.008098547516554387, 0.012300000947542748, 0.009742423624717372,
            -0.00015527016781152568, -0.001516121486514775, 0.00039198863340730465,
        ),
    ),
}


def _bounded(value, bound):
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and -bound <= value <= bound
    )


def model(variant="r2", delta_g=0, trunk_shift_mm=(0, 0, 0)):
    """Build an independent model. Apply extra mass/offset in the trunk frame."""
    if not isinstance(variant, str) or (variant != "legacy" and variant not in _R2):
        raise ValueError("unknown offline inertia variant")
    if (
        not _bounded(delta_g, 300)
        or not isinstance(trunk_shift_mm, (list, tuple, np.ndarray))
        or np.shape(trunk_shift_mm) != (3,)
        or not all(_bounded(x, 8) for x in trunk_shift_mm)
    ):
        raise ValueError("expected extra mass within ±300 g and three shifts within ±8 mm")

    source = (plant.ROOT / "models/f00.xml").read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("unexpected F00 source, recheck the component budget")
    xml = source.decode("utf-8")
    if variant != "legacy":
        mass, center_mm, inertia = _R2[variant]
        root = ET.fromstring(source)
        node = root.find("worldbody/body[@name='trunk']/inertial")
        node.set("mass", str(mass))
        node.set("pos", " ".join(str(x / 1000) for x in center_mm))
        node.set("fullinertia", " ".join(map(str, inertia)))
        xml = ET.tostring(root, encoding="unicode")
    m = mj.MjModel.from_xml_string(xml)
    shift = np.asarray(trunk_shift_mm, dtype=float)
    if delta_g or np.any(shift):
        # Same radius-of-gyration assumption as tools/check_loaded_f00.py.
        trunk = m.body("trunk")
        before = float(trunk.mass[0])
        # Keep the original scalar precision for exact legacy replays.
        extra = delta_g if variant == "legacy" else float(delta_g)
        after = before + extra / 1000
        trunk.mass[0] = after
        trunk.inertia[:] *= after / before
        trunk.ipos[:] += shift / 1000
        mj.mj_setConst(m, mj.MjData(m))
    return m
