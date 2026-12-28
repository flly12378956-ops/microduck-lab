"""Offline printable measurement cards. No network, device access or form submissions."""

import argparse
from pathlib import Path
from math import pi, sin, cos

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

W, H = A4
FOREGROUND = "#15374B"
MID = "#405F77"
TEAL = "#006960"
PALE = "#EBF7F4"
BLUE = "#205D96"
ICE = "#F0F6FC"
STOP = "#982F27"
LIGHT = "#D5E2EC"
RED_BG = "#FCEFEB"
WHITE = "#FFFFFF"


def build(dest, font, bold):
    if dest.exists():
        raise FileExistsError("Choose a new filename for a blank record")
    for key, file in (("regular", font), ("heavy", bold)):
        pdfmetrics.registerFont(TTFont(key, str(file)))
    dest.parent.mkdir(exist_ok=True, parents=True)
    c = Canvas(str(dest), pagesize=A4, pageCompression=1)
    c.setTitle("Microduck  |  R2 装前测量卡")
    c.setAuthor("Microduck Lab")
    labels = set()

    def box(x, y, w, h, color, r=0):
        c.setFillColor(HexColor(color))
        c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=0)

    def dot(x, y, r, color):
        c.setFillColor(HexColor(color))
        c.circle(x, H - y, r, fill=1, stroke=0)

    def line(x, y, xx, yy, color=LIGHT, weight=0.8):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(weight)
        c.line(x, H - y, xx, H - yy)

    def text(x, y, s, size=11, color=FOREGROUND, heavy=False, width=None, center=False):
        f = "heavy" if heavy else "regular"
        size = (
            min(size, size * width / pdfmetrics.stringWidth(s, f, size))
            if width
            else size
        )
        if size < 9.5 or set(map(ord, s)) - set(pdfmetrics.getFont(f).face.charWidths):
            raise ValueError("Check typeface and available width for " + s)
        c.setFillColor(HexColor(color))
        c.setFont(f, size)
        (c.drawCentredString if center else c.drawString)(x, H - y, s)

    def mid(x, y, s, w, size=10.5, color=FOREGROUND, heavy=True):
        text(x, y, s, size, color, heavy, w, True)

    def field(label, x, y, w, h=20, n=5):
        if label in labels or min(x, y, W - x - w, H - y - h) < 20:
            raise ValueError("Field layout " + label)
        labels.add(label)
        c.acroForm.textfield(
            name=label,
            tooltip=label,
            x=x,
            y=H - y - h,
            width=w,
            height=h,
            maxlen=n,
            fontName="Helvetica",
            fontSize=11,
            borderStyle="solid",
            borderWidth=0.6,
            borderColor=HexColor("#88A1B6"),
            textColor=HexColor(FOREGROUND),
            fillColor=HexColor(WHITE),
            annotationFlags="print",
            forceBorder=True,
            fieldFlags="doNotSpellCheck",
            value="",
        )

    def start(n, label, ref):
        c.bookmarkPage("p" + str(n))
        c.addOutlineEntry(label, "p" + str(n))
        box(30, 24, 3, 41, TEAL)
        text(
            43, 33, "MICRODUCK    /    V23.4   R2     +     装前测量卡", 10, TEAL, True
        )
        text(42, 61, label, 21, FOREGROUND, True, 367)
        mid(483, 33, ref, 161, 10.4, BLUE)
        mid(483, 60, "断电  /  拆下配合件  /  单位 mm", 162, 10.2, STOP)
        line(30, 76, W - 30, 76)
        text(
            30,
            94,
            "可打印手填，也可在白框填数字后另存。空白表示未测。记录不会自动判定合格。",
            10.6,
            MID,
            False,
            530,
        )

    def footer(n):
        line(30, 794, W - 30, 794)
        text(
            30,
            813,
            "保存在本地   /   位置号按图册第 7 页   /   图示不按比例，不能作量规",
            10,
            MID,
        )
        mid(529, 813, "0" + str(n) + "   /   02", 70, 10.5, TEAL)

    def grid(y, titles, items, rowh, width0=74):
        cell = (535 - width0) / (len(titles) - 1)
        box(30, y, 535, 24, FOREGROUND, 3)
        mid(30 + width0 / 2, y + 16, titles[0], width0 - 5, 10.5, WHITE)
        for i, k in enumerate(titles[1:]):
            mid(30 + width0 + (i + 0.5) * cell, y + 16, k, cell - 3, 10.2, WHITE)
        for j, (lab, slug) in enumerate(items):
            top = y + 24 + j * rowh
            box(30, top, 535, rowh, PALE if j % 2 == 0 else ICE)
            mid(
                30 + width0 / 2,
                top + rowh / 2 + 3.7,
                lab,
                width0 - 3,
                10.8,
                TEAL if j % 2 == 0 else BLUE,
            )
            for i in range(len(titles) - 1):
                field(
                    slug + "_" + str(i + 1),
                    32 + width0 + i * cell,
                    top + 2,
                    cell - 4,
                    rowh - 4,
                )

    start(1, "腿部双盘和两处预埋螺母", "图册 05、08–17、28、30–31")
    box(30, 109, 535, 113, ICE, 5)
    text(42, 129, "01    从隔环内面量到螺尖", 12, BLUE, True)
    box(59, 160, 33, 31, FOREGROUND, 9)
    for x, w, label, color in [
        (92, 21, "W02", MID),
        (113, 57, "叉板", BLUE),
        (170, 67, "W01", TEAL),
    ]:
        box(x, 154, w, 44, color)
        mid(x + w / 2, 148, label, 31, 9.8, color)
    box(84, 170, 216, 12, "#ADBDCA")
    line(237, 148, 237, 203, STOP, 1.1)
    line(300, 162, 300, 203, STOP, 1.1)
    line(237, 196, 300, 196, STOP, 1.1)
    mid(268, 214, "约 1.80", 60, 10.6, STOP)
    text(321, 133, "M3×6 低圆头 S01，先不接舵盘。", 10.8, FOREGROUND, True, 234)
    text(321, 151, "外垫 0.50，叉板底约 1.70，内隔环 2.00。", 10.6, MID, False, 233)
    text(321, 168, "用实际零件叠好，头下贴平再量。", 10.6, MID)
    text(321, 186, "每面先贴 1 号标，正对该面顺时针编号。", 10.6, MID, False, 234)
    text(321, 204, "每格填一颗的露出量，不含中心件。", 10.6, MID)
    data = [(s + str(i), "S01_" + s + str(i)) for s in ("L", "R") for i in range(5)]
    grid(
        235,
        ["轴位"]
        + ["主动 " + str(i + 1) for i in range(4)]
        + ["被动 " + str(i + 1) for i in range(4)],
        data,
        24.5,
        56,
    )
    box(30, 515, 535, 49, RED_BG, 5)
    text(
        42,
        535,
        "约 1.80 是几何算例。入口倒角和螺尖会减少有效啮合。",
        11.3,
        STOP,
        True,
        508,
    )
    text(
        42,
        552,
        "盘内牙深、有效啮合和背后空隙未核准，先不锁。不能减薄内隔环来增加伸入量。",
        10.6,
        FOREGROUND,
        False,
        509,
    )
    text(30, 590, "02    U08 和 U14 各查四个侧孔", 13, TEAL, True)
    text(
        30,
        609,
        "记录到螺母近端后剩余的螺长。左右按机器人自身方向，每端两孔先贴 1、2 标签。",
        10.5,
        MID,
        False,
        534,
    )
    grid(
        621,
        ["桥 / 横梁", "左 1", "左 2", "右 1", "右 2"],
        [("U08", "U08"), ("U14", "U14")],
        27,
        115,
    )
    text(
        30,
        721,
        "U08    M3×10 圆柱头，每颗头下加 1 片 W07 厚 1.50。按普通 M3 预埋螺母，余长约 3.19。",
        10.5,
        FOREGROUND,
        True,
        535,
    )
    text(
        30,
        740,
        "U14    左两颗 M3×10，右两颗 M3×12，用 ISO 7380-1 低圆头，不加垫。不重复装母。",
        10.5,
        FOREGROUND,
        True,
        535,
    )
    text(
        30,
        766,
        "确认金属件类型。盲孔或铜柱需另核深度。螺母跟转、未吃满牙、顶底或碰壳都停。",
        11,
        STOP,
        True,
        534,
    )
    footer(1)
    c.showPage()

    start(2, "XL330 盘侧、背壳分开量", "图册 05、23–26、30、43–44")
    text(30, 121, "03    S05 盘侧   /   M2×6 TAP + 金属平垫 W06", 13, TEAL, True)
    box(30, 133, 535, 116, PALE, 5)
    x = 100
    y = 191
    dot(x, y, 51, TEAL)
    dot(x, y, 24, WHITE)
    for i in range(4):
        a = i * pi / 2
        xx = x + 36 * sin(a)
        yy = y - 36 * cos(a)
        dot(xx, yy, 15, "#B4C6D3")
        dot(xx, yy, 7, FOREGROUND)
        mid(xx, yy + 3.3, str(i + 1), 10, 9.8, WHITE)
    line(107, 170, 153, 153, STOP, 1.3)
    text(
        163,
        157,
        "垫片伸入中心孔约 0.5。先检查中央紧固件和工具。",
        11.1,
        STOP,
        True,
        389,
    )
    text(
        163,
        179,
        "每孔头下用 2.2 × 5 × 0.50 平垫，穿 3 mm 板后名义露 2.50。",
        10.6,
        FOREGROUND,
        False,
        387,
    )
    text(
        163,
        198,
        "量板内面到尖端。计入测量误差后须小于 3.00 mm。",
        10.8,
        FOREGROUND,
        True,
        388,
    )
    text(
        163,
        217,
        "垫片翘起、滑入孔内、擦轴或挡工具都停。不要靠拧紧压平。",
        10.5,
        MID,
        False,
        390,
    )
    text(
        163,
        235,
        "在非活动面标出 1 号位，面对孔列顺时针记数。下表同理。",
        10.5,
        MID,
        False,
        390,
    )
    heads = [("H0  偏航", "H0"), ("H1  横滚", "H1"), ("H2  下喙", "H2")]
    titles = ["位置", "孔 1", "孔 2", "孔 3", "孔 4"]
    grid(258, titles, [(a, "S05_" + b) for a, b in heads], 26, 108)
    text(30, 388, "04    S06 背壳   /   先核准允许伸入量", 13, BLUE, True)
    box(30, 401, 535, 137, ICE, 5)
    for left, w, txt, color in [
        (81, 52, "板 3", BLUE),
        (133, 78, "入口 4.5", MID),
        (211, 61, "小孔", TEAL),
    ]:
        mid(left + w / 2, 426, txt, w - 2, 10.5, color)
        box(left, 436, w, 51, color)
    box(61, 446, 20, 31, FOREGROUND, 5)
    box(81, 453, 130, 17, WHITE)
    box(211, 455, 61, 13, WHITE)
    box(81, 457, 173, 9, "#B5C3D0")
    line(211, 433, 211, 495, STOP, 1.1)
    line(254, 457, 254, 495, STOP, 1.1)
    line(211, 493, 254, 493, STOP, 1.1)
    mid(232, 510, "约 2.5", 65, 10.5, STOP)
    mid(168, 527, "图示为 10 mm 候选件，勿拧入试深", 230, 10.3, STOP)
    text(289, 423, "三台共 12 孔，背孔中心距 16 × 30 mm。", 10.7, BLUE, True, 264)
    text(
        289, 443, "随箱 8 mm 穿板露 5，越过入口仅约 0.5。", 10.6, FOREGROUND, False, 264
    )
    text(
        289, 462, "候选 10 mm 穿板露 7，越过入口约 2.5。", 10.6, FOREGROUND, False, 264
    )
    text(289, 481, "这段长度包括尖端，不能当作完整啮合长度。", 10.6, MID, False, 264)
    text(289, 500, "下表填实际板内面至尖端的距离。", 10.6, FOREGROUND, True, 264)
    text(289, 519, "每台统一一种待核长度，在最右列记 8 或 10。", 10.5, MID, False, 264)
    grid(548, titles + ["螺长"], [(a, "S06_" + b) for a, b in heads], 27, 108)
    box(30, 670, 535, 100, RED_BG, 5)
    text(42, 692, "先把这段话发给 ROBOTIS 或授权经销商", 11.6, STOP, True, 510)
    text(
        42,
        713,
        "我用 XL330-M288-T 背面四个安装孔固定 3 mm 板。请确认可用自攻螺丝的牙型、规格、",
        10.6,
        FOREGROUND,
        False,
        511,
    )
    text(
        42,
        731,
        "最小有效啮合、最大允许伸入和拧紧扭矩。PHS M2×10 TAP 伸入 7 mm 是否获准？",
        10.6,
        FOREGROUND,
        False,
        511,
    )
    text(
        42,
        754,
        "未核准前只对位。不得拿螺丝探底，不向舵机内部插入量针。",
        11,
        STOP,
        True,
        511,
    )
    footer(2)
    c.showPage()
    c.save()
    return len(labels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--regular", required=True, type=Path, help="Local Chinese TTF")
    cli.add_argument("--bold", required=True, type=Path, help="Local Chinese bold TTF")
    args = cli.parse_args()
    print(build(args.destination, args.regular, args.bold), "empty fields")
