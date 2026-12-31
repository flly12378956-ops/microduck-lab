"""OpenCV ArUco 4x4/50 tag observations. Camera Z (metres), measured from the camera optical centre."""

from pathlib import Path
import cv2
import numpy as np

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _range_edges(gray, pix, side_px):
    """Require a local black-to-white transition on every measured edge."""
    edges = np.roll(pix, -1, axis=0) - pix
    inward = np.column_stack((-edges[:, 1], edges[:, 0])) / np.linalg.norm(edges, axis=1)[:, None]
    points = pix[:, None, :] + np.linspace(0.2, 0.8, 5)[:, None] * edges[:, None, :]
    far = min(8.0, max(3.0, side_px / 12))
    offsets = np.array([-far, -1.5, 1.5, far])[:, None, None, None]
    xy = points + offsets * inward[:, None, :]
    pixels = cv2.remap(gray, xy.reshape(4, -1, 2).astype("float32"), None, cv2.INTER_LINEAR)
    white, outer, inner, black = pixels.reshape(4, 4, 5).astype(float)
    # A blurred side cannot supply its own contrast reference. Require each
    # near-edge sample group to reach the corresponding quarter of the span.
    light = np.median(white, axis=1).max()
    dark = np.median(black, axis=1).min()
    margin = (light - dark) / 4
    return bool(
        margin > 0
        and np.median(outer, axis=1).min() >= light - margin
        and np.median(inner, axis=1).max() <= dark + margin
    )


def read_tag(image, tag_id, calibration=None, *, include_y=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY, params).detectMarkers(gray)
    found = [] if ids is None else [c[0] for c, i in zip(corners, ids.ravel()) if int(i) == tag_id]
    if len(found) != 1:
        return None
    pix = found[0].astype(float)
    if np.linalg.norm(pix - np.roll(pix, 1, axis=0), axis=1).min() < 16:
        return None
    # Perspective preserves the diagonal intersection of the printed square.
    # Averaging projected corners biases an oblique tag toward its nearer edge.
    a, b, c, d = pix
    try:
        u, v = np.linalg.solve(np.column_stack((c - a, b - d)), b - a)
    except np.linalg.LinAlgError:
        return None
    if not (0 < u < 1 and 0 < v < 1):
        return None
    cx = a[0] + u * (c[0] - a[0])
    rec = dict(
        target_id=f"tag:{tag_id}",
        confidence=1.0,
        x=float(2 * cx / w - 1),
        range_m=None,
        range_error_m=None,
    )
    if include_y:
        cy = a[1] + u * (c[1] - a[1])
        rec["y"] = float(2 * cy / h - 1)
    if calibration is None:
        return rec
    try:
        if list(calibration["resolution_px"]) != [w, h]:
            return rec
        K = np.asarray(calibration["K"], dtype=float)
        D = np.asarray(calibration["dist"], dtype=float).ravel()
        size = float(calibration["tag_black_width_m"])
        err = float(calibration["validated_error_m"])
        lo, hi = map(float, calibration["validated_z_interval_m"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return rec
    if (
        K.shape != (3, 3)
        or not np.array_equal(K[2], [0, 0, 1])
        or K[0, 1] != 0
        or K[1, 0] != 0
        or D.size not in (4, 5, 8, 12, 14)
        or not np.isfinite(K).all()
        or not np.isfinite(D).all()
        or not np.isfinite([size, err, lo, hi]).all()
        or not 0 < lo < hi
        or not 0 < err <= 0.035
        or min(K[0, 0], K[1, 1], size) <= 0
    ):
        return rec
    s = size / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
    ok, rv, tv, errors = cv2.solvePnPGeneric(obj, pix, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    candidates = list(zip(rv, tv, errors)) if ok else []
    # Rectified frontal squares can be numerically degenerate for the planar solver.
    valid, r, t = cv2.solvePnP(obj, pix, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if valid:
        projected = cv2.projectPoints(obj, r, t, K, D)[0].reshape(-1, 2)
        candidates.append((r, t, np.sqrt(np.mean((pix - projected) ** 2))))
    candidates.sort(key=lambda pose: float(np.ravel(pose[2])[0]))
    poses = []
    for r, t, e in candidates:
        z = float(t.ravel()[2])
        normal = cv2.Rodrigues(r)[0][:, 2]
        if float(np.ravel(e)[0]) <= 1.5 and z > 0 and abs(float(normal[2])) >= 0.65:
            poses.append(z)
    if not poses or max(poses) - min(poses) > err:
        return rec
    z = poses[0]
    side_px = np.linalg.norm(pix - np.roll(pix, 1, axis=0), axis=1).min()
    if lo <= z <= hi and 1.5 * z / side_px <= err and _range_edges(gray, pix, side_px):
        rec.update(range_m=z, range_error_m=err)
    return rec


def write_marker(path, id=7):
    a = cv2.aruco.generateImageMarker(DICTIONARY, id, 6)
    rects = []
    for row, col in zip(*np.where(a == 0)):
        rects.append(
            f'<rect x="{10 + col * 80 / 6:.8f}" y="{10 + row * 80 / 6:.8f}" width="{80 / 6 + 0.00001:.8f}" height="{80 / 6 + 0.00001:.8f}"/>'
        )
    Path(path).write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="104mm" viewBox="0 0 100 104"><rect width="100" height="104" fill="white"/><g fill="black">'
        + "".join(rects)
        + '</g><text x="50" y="97" font-size="3" text-anchor="middle">Microduck / 4x4-50 ID 7 / black edge 80 mm</text></svg>',
        encoding="utf8",
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("use a new file")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_marker(args.out)
