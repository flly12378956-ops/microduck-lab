"""Produce flat, dimensioned station cards. Print at 100%, landscape A4."""

from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from compare_stations import DICTIONARY


def card(tag, directory):
    cells = cv2.aruco.generateImageMarker(DICTIONARY, tag, 6)
    markup = []
    for y, x in zip(*np.where(cells == 0)):
        markup.append(
            f'<rect x="{30 + x * 80 / 6:.6f}" y="{45 + y * 80 / 6:.6f}" width="{80 / 6 + 0.00002:.6f}" height="{80 / 6 + 0.00002:.6f}"/>'
        )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" viewBox="0 0 297 210"><rect width="297" height="210" fill="white"/>'
        + '<g fill="black">'
        + "".join(markup)
        + '</g><rect x="125" y="44" width="82" height="82" fill="none" stroke="#909090" stroke-width=".3"/>'
        + f'<text x="30" y="28" font-family="sans-serif" font-size="7">Microduck station {tag} / ArUco 4x4-50</text>'
        + '<text x="30" y="143" font-family="sans-serif" font-size="4">Print at 100%. Black marker 80 x 80 mm. Place flat inspection sample inside the right square.</text></svg>'
    )
    path = directory / f"station_{tag}_A4.svg"
    path.write_text(svg, encoding="utf8")
    # Decode the generated vector cells after rasterization at five pixels per millimetre.
    pic = np.full((1050, 1485), 255, np.uint8)
    for rect in ET.fromstring(svg).findall(".//{*}g/{*}rect"):
        x, y, w, h = [float(rect.attrib[k]) for k in ("x", "y", "width", "height")]
        pic[round(y * 5) : round((y + h) * 5), round(x * 5) : round((x + w) * 5)] = 0
    ids = cv2.aruco.ArucoDetector(DICTIONARY).detectMarkers(pic)[1]
    assert ids is not None and list(ids.ravel()) == [tag]
    return path


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    directory = cli.parse_args().out
    directory.mkdir(parents=True, exist_ok=False)
    for n in (7, 12):
        print(card(n, directory))
