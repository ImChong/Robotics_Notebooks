"""L4.1 幕内动画按实录分句驱动。纯本地合成，无联网及配音调用。"""

import argparse
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import cairo
import replay
from story import outro, scenes

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
PREVIEW = HERE / "preview"
W, H, FPS = 1920, 1080, 25
BG, FG, SOFT, DIM = "091723", "f1f7fe", "abc3d7", "57758d"
TEAL, BLUE, FIRE, GOLD = "38e7c8", "61b6ff", "ff9663", "ffdb81"
CJK, MATH = "Noto Sans CJK SC", "DejaVu Sans"
DATA = replay.load()
OLD, NEW = DATA["delayed"], DATA["repaired"]
OMEGA = math.sqrt(replay.walk.W2)


def unit(f):
    return min(1, max(0, f))


def ease(f):
    t = unit(f)
    return t * t * (3 - 2 * t)


@lru_cache(None)
def rgb(col):
    return tuple(int(col[i : i + 2], 16) / 255 for i in (0, 2, 4))


def ink(col, opacity=1):
    c.set_source_rgba(*rgb(col), opacity)


def rect(x, y, w, h, col, opacity=1):
    ink(col, opacity)
    c.rectangle(x, y, w, h)
    c.fill()


def path(points, col, width=3, alpha=1, dash=()):
    c.new_path()
    for x, y in points:
        c.line_to(x, y)
    ink(col, alpha)
    if width:
        c.set_line_width(width)
        c.set_dash(dash)
        c.stroke()
        c.set_dash(())
    else:
        c.close_path()
        c.fill()


def line(x, y, u, v, *args):
    path([(x, y), (u, v)], *args)


def arrow(x, y, u, v, col, w=6):
    d = math.hypot(u - x, v - y)
    if d < 3:
        return
    a, b = (u - x) / d, (v - y) / d
    h = min(d * 0.7, 3 * w)
    k, j = u - a * h, v - b * h
    line(x, y, k, j, col, w)
    path(
        [(u, v), (k + b * h * 0.56, j - a * h * 0.56), (k - b * h * 0.56, j + a * h * 0.56)], col, 0
    )


def dot(x, y, r, col, alpha=1, width=0):
    c.arc(x, y, r, 0, math.tau)
    ink(col, alpha)
    if width:
        c.set_line_width(width)
        c.stroke()
    else:
        c.fill()


def marker(x, y, col, diamond=False, r=16):
    dot(x, y, r * 2.2, col, 0.14)
    if diamond:
        for s, fill in ((r * 1.42, BG), (r * 1.16, col)):
            path([(x - s, y), (x, y - s), (x + s, y), (x, y + s)], fill, 0)
    else:
        dot(x, y, r + 4, BG)
        dot(x, y, r, col)
        dot(x, y, r * 0.35, BG)


def txt(x, y, s, size, col=FG, bold=False, anchor=0, font=CJK, alpha=1):
    c.select_font_face(font, cairo.FONT_SLANT_NORMAL, int(bold))
    c.set_font_size(size)
    w = c.text_extents(s).x_advance
    if x - anchor * w < 0 or x + (1 - anchor) * w > W:
        raise ValueError(f"文字越界 {s} @ {x} {w}")
    ink(col, alpha)
    c.move_to(x - anchor * w, y)
    c.show_text(s)


def mid(x, y, s, size, col=FG, bold=False, **kw):
    txt(x, y, s, size, col, bold, 0.5, **kw)


def formula(x, y, s, size=56, col=FG):
    txt(x, y, s, size, col, False, 0, MATH)


def halo(x, y, r, col, alpha):
    g = cairo.RadialGradient(x, y, 0, x, y, r)
    g.add_color_stop_rgba(0, *rgb(col), alpha)
    g.add_color_stop_rgba(1, *rgb(col), 0)
    c.set_source(g)
    c.paint()


@lru_cache(maxsize=16)
def robot_image(key):
    return cairo.ImageSurface.create_from_png(str(HERE / "g1/cache" / (key + ".png")))


def robot(cam, k=0, zoom=1, opacity=1):
    key = "top" if cam == "top" else f"{cam}/{round(k):04d}"
    c.save()
    c.rectangle(0, 102, W, 812)
    c.clip()
    c.translate(503, 507)
    c.scale(zoom, zoom)
    c.set_source_surface(robot_image(key), -450, -450)
    c.paint_with_alpha(opacity)
    c.restore()


def header(n, elapsed, dur):
    path([(92, 67), (109, 45), (133, 69), (152, 47)], TEAL, 5)
    for x, y in ((92, 67), (109, 45), (133, 69), (152, 47)):
        dot(x, y, 6, TEAL)
    txt(185, 70, "运动控制", 34, FG, True)
    txt(370, 70, "L4.1", 35, TEAL, True, font=MATH)
    txt(505, 70, "线性倒立摆、支撑域与捕获点", 32, SOFT)
    txt(1824, 68, f"{n + 1:02}   /   {len(scenes):02}", 30, SOFT, False, 1, MATH)
    for i in range(len(scenes)):
        x = 1210 + i * 22
        rect(x, 51, 15, 9, TEAL if i < n else DIM, 0.9 if i < n else 0.5)
        if i == n:
            rect(x, 51, 15 * elapsed / dur, 9, TEAL)
    line(95, 100, 1825, 100, DIM, 2, 0.35)


def title(s, tag=""):
    txt(100, 210, s, 66, FG, True)
    if tag:
        txt(1820, 205, tag, 35, SOFT, False, 1)


def support(x, u, y):
    rect(x, y - 16, u - x, 32, TEAL, 0.22)
    line(x, y, u, y, TEAL, 6)
    for i in (x, u):
        line(i, y - 21, i, y + 21, TEAL, 5)


def caption(s):
    if not s:
        return
    mid(960, 1017, s, 59, FG, True)


def backdrop():
    global c
    base = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(base)
    rect(0, 0, W, H, BG)
    halo(450, 430, 1010, "174364", 0.44)
    halo(1780, 875, 880, "09534e", 0.13)
    for x in range(0, W, 64):
        for y in range(130, 910, 64):
            dot(x, y, 1.4, "5585a6", 0.21)
    rect(0, 926, W, 154, "050f1a", 0.7)
    line(96, 926, 1824, 926, DIM, 2, 0.35)
    return base


class Beat:
    """根据当前幕字幕序号取动画进度。"""

    def __init__(self, scene, t):
        self.t = t
        self.local = t - scene["start"]
        self.cues = scene["cues"]
        self.i = sum(t >= q["start"] for q in self.cues) - 1
        self.end = scene["end"]
        self.title = scene["title"]

    def since(self, k):
        return self.t - self.cues[k]["start"]

    def move(self, k, length=1, offset=0):
        return ease((self.since(k) - offset) / length)

    def span(self, k, j):
        return ease(self.since(k) / (self.cues[j]["start"] - self.cues[k]["start"]))


def g1(b, key):
    if key == "intro":
        robot("hero", 10 + 32 * b.move(0, 3.2), 1 + 0.022 * b.move(0, 10))
        txt(942, 286, "单脚支撑   /   思考题", 37, TEAL, True)
        txt(934, 451, "只靠左脚，", 105, FG, True)
        txt(934, 585, "能停住吗？", 105, TEAL, True)
        line(946, 666, 1694, 666, DIM, 2, 0.7)
        txt(946, 755, "Unitree G1   ·   接触几何示意", 40, SOFT)
        if b.i >= 4:
            txt(946, 829, "接下来对照两次平面仿真", 37, FG)
        return
    if key == "contact":
        move = b.span(2, 3)
        k = 12 + int(60 * move) + 47 * b.move(3, 2)
        overhead = b.move(4, 0.52)
        if overhead < 1:
            robot("feet", k, 1, 1 - overhead)
        if overhead > 0:
            robot("top", 0, 0.97 + 0.045 * b.move(4, 5), overhead)
        txt(985, 262, "G1   /   接触几何示意", 36, TEAL, True)
        txt(975, 405, "双脚着地" if k >= 72 else "右脚悬空", 84, FG, True)
        txt(979, 528, "8 个接触点" if k >= 72 else "4 个接触点", 73, TEAL, True)
        line(987, 596, 1750, 596, DIM, 2, 0.75)
        if b.i >= 4:
            txt(980, 704, "最外圈围出的凸包", 47, FG)
            txt(980, 796, "支撑多边形", 58, TEAL, True)
        else:
            txt(980, 704, "每脚 4 个球形碰撞体", 46, FG)
            txt(980, 791, "仅示意接地位置，未测压力", 36, SOFT)
        return
    robot("hero", 119 * b.move(0, 4.5), 0.98)
    txt(930, 228, "模型的边界", 42, TEAL, True)
    txt(930, 364, "脚在哪里接地？", 63, FG, True)
    txt(934, 437, "看几何与接触状态", 41, SOFT)
    if b.i >= 1:
        txt(930, 566, "脚下哪里受力大？", 63, FG, True)
        txt(934, 638, "看压力分布或足底力与力矩", 41, SOFT)
    if b.i >= 3:
        line(936, 715, 1768, 715, DIM, 2)
        txt(933, 811, "L4.2    质心动力学与角动量", 46, TEAL, True)


def pressure(b, key):
    title(b.title, "共面接触   /   压力示意")
    balance = key == "balance"
    front = (
        (0.61 + 0.17 * math.sin(b.local * 0.85)) if not balance else (0.57 + 0.43 * b.move(3, 2.1))
    )
    back = 1 - front
    x = 225 + 690 * front
    line(135, 698, 1000, 698, DIM, 3)
    support(225, 915, 698)
    for i, u in enumerate([225, 915]):
        f = [back, front][i]
        if f > 0.001 and not (balance and i and front > 0.98):
            arrow(u, 677, u, 677 - 300 * f, TEAL, 9)
        mid(u, 770, ["脚跟", "脚尖"][i], 37, SOFT)
        if balance and i:
            # 总压力与脚尖压力重合时，数值放到箭头外侧。
            txt(u + 25, 635 - 229 * f, f"{100 * f:.0f}%", 42, TEAL, True)
        else:
            mid(u, 635 - 300 * f, f"{100 * f:.0f}%", 46, TEAL, True)
    # 两端竖直压力的合力，力臂按受力比例划分。
    if balance or b.i >= 1:
        arrow(x, 683, x, 338, BLUE, 10)
        mid(x, 310, "总压力", 41, BLUE, True)
        marker(x, 698, BLUE, r=18)
        mid(x, 848, "压力中心", 43, BLUE, True)
    if not balance:
        txt(1100, 368, "脚跟与脚尖分担压力", 48, FG, True)
        if b.i >= 1:
            txt(1102, 473, "哪边压力大，蓝点就偏向哪边", 38, SOFT)
        if b.i >= 2:
            txt(1102, 573, "只推不拉   ·   总压力为正", 40, TEAL)
        if b.i >= 4:
            line(1107, 632, 1800, 632, DIM, 2)
            txt(1102, 717, "压力中心  CoP", 49, FG, True)
            txt(1102, 804, "与零力矩点  ZMP  重合", 49, BLUE, True)
    else:
        for j, (a, s) in enumerate(
            [("前后翻", "零"), ("左右翻", "零"), ("绕竖直轴扭转", "可以非零")]
        ):
            if b.i >= min(j, 2):
                y = 353 + j * 117
                txt(1095, y, a, 46, FG)
                txt(1785, y, s, 46, TEAL if j < 2 else GOLD, True, 1)
                line(1100, y + 34, 1790, y + 34, DIM, 2, 0.63)
        if b.i >= 3:
            txt(1094, 753, "触边后，向前余量为零", 50, FIRE, True)
            if b.i >= 4:
                txt(1094, 831, "还要看身体的位置和速度", 41, SOFT)


def mechanics(b, key):
    title(b.title, "侧视图   /   向右为前")
    force = key == "force"
    brake = key == "brake"
    x, y, ground = 685, 375, 765
    p = 417 + 470 * b.move(2, 2.4) if brake else 417
    a = x - p
    line(123, ground, 1005, ground, DIM, 4)
    support(220, 932, ground)
    line(216, y, 946, y, DIM, 2, 0.8, [8, 10])
    line(x, y, x, ground, SOFT, 3, 0.65, [9, 11])
    if force:
        # 力三角形是几何三角形的 0.62 倍。
        path([(p, ground), (x, ground), (x, y)], TEAL, 0, 0.09)
        q, r = p + 0.62 * a, ground - 0.62 * (ground - y)
        path([(p, ground), (p, r), (q, r)], GOLD, 0, 0.12)
        arrow(p, ground, p, r, GOLD)
        arrow(p, r, q, r, GOLD)
        txt(320, r + 140, "Fz", 42, GOLD, font=MATH)
        mid((p + q) / 2, r - 26, "Fx", 40, GOLD, font=MATH)
        mid((p + x) / 2, ground - 46, "x − p", 39, TEAL, font=MATH)
        mid(x + 54, (ground + y) / 2, "h", 46, TEAL, font=MATH)
    elif not brake:
        line(231, ground, 231, y, TEAL, 3)
        for v in (ground, y):
            line(212, v, 250, v, TEAL, 3)
        mid(177, 580, "h", 52, TEAL, font=MATH)
    if key != "model" or b.i >= 1:
        line(p, ground, x, y, SOFT, 13)
        if not brake and (force or b.i >= 4):
            arrow(p, ground, x, y, BLUE, 8)
        marker(p, ground, BLUE, r=20)
        mid(p, 851, "p", 47, BLUE, True, font=MATH)
    if brake:
        arrow(x, y - 88, x + 156, y - 88, TEAL, 7)
        txt(x + 174, y - 73, "速度", 35, TEAL)
        if abs(a) > 12:
            arrow(x, y, x + 0.91 * a, y, FIRE, 8)
            mid(x + 0.91 * a, y + 79, "加速度", 39, FIRE, True, alpha=unit((abs(a) - 85) / 52))
    dot(x, y, 54, GOLD, 0.11)
    dot(x, y, 33, GOLD)
    if not brake:
        mid(x, y - 64, "质心", 41, GOLD, True)
        mid(x, 851, "x", 47, GOLD, True, font=MATH)
    else:
        mid(x, 851, "质心", 40, GOLD, True, alpha=unit((abs(a) - 84) / 30))
    if key == "model":
        for i, (s, t) in enumerate(
            [
                ("质心", "全部质量集中在一点"),
                ("恒高", "高度 h 保持不变"),
                ("角动量", "忽略绕质心的变化"),
                ("外力", "只计重力与地面力"),
            ]
        ):
            if b.i >= i:
                txt(1065, 340 + i * 112, s, 44, TEAL, True)
                txt(1243, 340 + i * 112, t, 42, FG)
        if b.i >= 4:
            line(1070, 738, 1780, 738, DIM, 2)
            txt(1065, 822, "p 是地面合力的作用位置", 43, BLUE, True)
    elif force:
        txt(1060, 331, "力的比值等于边长的比值", 43, SOFT)
        if b.i >= 1:
            formula(1060, 443, "Fx / Fz", 61, GOLD)
        if b.i >= 2:
            formula(1280, 443, "= (x − p) / h", 61, TEAL)
        if b.i >= 3:
            formula(1060, 573, "Fx = ma     Fz = mg", 55)
        if b.i >= 4:
            line(1066, 653, 1792, 653, DIM, 2)
            formula(1060, 770, "a = (g / h) (x − p)", 70, TEAL)
            txt(1062, 846, "a 水平加速度    g 重力加速度", 37, SOFT)
    else:
        formula(1060, 393, "a = (g / h) (x − p)", 68)
        before = x > p
        formula(
            1060,
            541,
            ("x > p     a > 0" if before else "x < p     a < 0")
            if abs(a) > 1e-5
            else "x = p     a = 0",
            54,
            FIRE,
        )
        txt(1058, 670, "向前加速" if before else "向前走，逐渐减速", 62, FG, True)
        if b.i >= 3:
            txt(1060, 808, "还需要知道当前速度", 48, TEAL, True)


def capture(b):
    title(b.title, "线性倒立摆   /   恒高")
    formula(120, 375, "ω = √(g / h)", 70, TEAL)
    if b.i >= 2:
        formula(120, 473, "g = 9.81 m/s²     h = 0.80 m", 45, SOFT)
        formula(120, 571, "ω ≈ 3.50 s⁻¹", 55)
    if b.i >= 3:
        formula(121, 758, "ξ = x + v / ω", 82, FG)
        txt(128, 838, "位置  x     速度  v     捕获点  ξ", 37, SOFT)
    x = 1104
    xi = x + 496 * b.move(3, 2)
    line(959, 686, 1802, 686, DIM, 4)
    line(x, 424, x, 686, GOLD, 3, 0.7, [8, 10])
    dot(x, 424, 31, GOLD)
    mid(x, 359, "质心", 42, GOLD, True)
    mid(x, 765, "x", 49, GOLD, True, font=MATH)
    if b.i >= 3:
        arrow(x + 42, 424, x + 288, 424, TEAL, 8)
        txt(x + 318, 438, "速度  v", 41, TEAL, True)
        arrow(x, 580, xi, 580, FG, 5)
        if xi > x + 180:
            mid((x + xi) / 2, 550, "v / ω", 48, font=MATH)
    if b.i >= 4:
        marker(xi, 686, TEAL, True, 23)
        mid(xi, 774, "捕获点  ξ", 48, TEAL, True)
        txt(919, 865, "恒高时，捕获点是发散运动分量的地面投影", 36, SOFT)


def stop(b):
    title(b.title, "固定支撑   /   无新增扰动")
    unstable = b.i >= 2
    y = 652
    support(170, 851, y)
    t = unit((b.local - 0.3) / 6.1) if not unstable else unit((b.since(2) - 0.3) / 6.2)
    if unstable:
        p, xi = 851, 851 + 65 * math.exp(1.13 * t)
        x = 851 + 65 * math.cosh(1.13 * t) - 190 * math.exp(-1.13 * t)
        # x + v/ω = p + 65 exp(ωt)
    else:
        p = 739
        xi = p
        x = p - 465 * math.exp(-4.2 * t)
    line(110, y, 1100, y, DIM, 2, 0.8)
    line(x, 392, x, y, SOFT, 3, 0.6, [7, 11])
    line(x, 392, p, y, SOFT, 8)
    dot(x, 392, 26, GOLD)
    mid(x, 328, "质心", 40, GOLD, True)
    arrow(x + 35, 392, x + 35 + (xi - x) * 0.54, 392, GOLD, 7)
    marker(p, y, BLUE, r=20)
    mid(p, y + 89, "p", 49, BLUE, True, font=MATH)
    marker(xi, y - 67, TEAL if not unstable else FIRE, True, 19)
    line(xi, y - 46, xi, y - 19, SOFT, 2)
    mid(
        xi + 48 if not unstable else xi,
        y - 104,
        "ξ",
        45,
        FIRE if unstable else TEAL,
        True,
        font=MATH,
    )
    mid(510, 850, "支撑区间不变", 39, SOFT)
    formula(1170, 364, "dξ/dt = ω (ξ − p)", 60)
    txt(1174, 444, "左边表示捕获点的移动速度", 37, SOFT)
    line(1176, 514, 1798, 514, DIM, 2)
    col = FIRE if unstable else TEAL
    formula(1170, 618, "ξ > p" if unstable else "ξ = p", 70, col)
    txt(1168, 734, "捕获点继续前移" if unstable else "捕获点保持不动", 51, FG, True)
    txt(1171, 821, "支点已推到前界" if unstable else "质心速度趋近于零", 40, col)


def planning(b):
    title(b.title, "规划   /   反馈")
    # 同一组预定落脚位置。只对本例轨迹作定量绘制。
    txt(119, 339, "经典预览控制", 44, TEAL, True)
    for j, (a, s) in enumerate(
        [("未来落脚计划", "ZMP 参考序列"), ("看未来几步", "预览控制"), ("生成运动", "质心轨迹")]
    ):
        x = 357 + 592 * j
        mid(x, 433, a, 36, SOFT)
        mid(x, 509, s, 53, FG, True, alpha=0.25 + 0.75 * b.move(1 if j != 2 else 2, 0.5, 0.4 * j))
        if j < 2:
            arrow(x + 190, 481, x + 402, 481, TEAL)
    line(120, 571, 1790, 571, DIM, 2, 0.6)
    if b.i >= 3:
        txt(119, 658, "本片的教学程序", 44, BLUE, True)
        for j, (a, s) in enumerate(
            [
                ("先给定", "质心轨迹"),
                ("由方程反算", "ZMP 参考位置"),
                ("用观测修正并限幅", "执行位置"),
            ]
        ):
            x = 357 + 592 * j
            mid(x, 756, a, 36, SOFT)
            mid(
                x,
                832,
                s,
                53,
                FG,
                True,
                alpha=0.25 + 0.75 * b.move(4 if j != 2 else 5, 0.6, 0.38 * j),
            )
            if j < 2:
                arrow(x + 190, 807, x + 399, 807, BLUE)


def delay(b):
    title(b.title, "平面仿真   /   种子 10")
    txt(108, 335, "控制时刻", 43, SOFT)
    txt(350, 337, "1.00 s", 58, FG, True, font=MATH)
    txt(845, 330, "采样周期   20 ms", 42, SOFT)
    if b.i >= 3:
        txt(1347, 330, "8 拍   =   160 ms", 46, FIRE, True)
    for j, (row, name, col) in enumerate([(OLD[50], "第一组", FIRE), (NEW[50], "修复组", TEAL)]):
        y = 546 + 244 * j
        txt(111, y + 14, name, 47, col, True)
        line(375, y, 1707, y, SOFT, 3)
        show = b.i >= (3 if j == 0 else 4)
        for k in range(11):
            x = 380 + k * 132
            tick = 40 + k
            active = show and tick == round(row["sensor"] / 0.02)
            dot(x, y, 17 if active else 9, col if active else SOFT)
            if k % 2 == 0:
                mid(
                    x,
                    y + 72,
                    f"{tick * 0.02:.2f} s",
                    34,
                    col if active else SOFT,
                    active,
                    font=MATH,
                )
            if active:
                mid(x, y - 63, "读到这拍", 41, col, True)
                arrow(x, y - 48, x, y - 20, col, 4)
        if not j and show:
            arrow(1689, y - 44, 632, y - 44, FIRE, 5)
    if b.i >= 1:
        line(1700, 409, 1700, 828, FG, 2, 0.55, [5, 9])


def compare(b, key):
    reveal = key == "compare"
    title(b.title, "1.30 s    /    左脚单支撑    /    mm")
    ax = lambda v: 978 + 5.48 * v
    for i, row in enumerate([OLD[65], NEW[65]]):
        y = 457 + i * 320
        show_x = reveal and (i == 0 or b.i >= 4)
        show_xi = show_x and b.i >= (2 if i == 0 else 4)
        first = "延迟组" if reveal else "第一组"
        second = "修复组" if reveal else "第二组"
        txt(110, y - 50, second if i else first, 46, FG, True)
        txt(110, y + 26, f"p  {row['zmp']:.2f}", 48, BLUE, True, font=MATH)
        if show_xi:
            txt(110, y + 96, f"ξ  {row['xi']:.2f}", 48, TEAL if i else FIRE, True, font=MATH)
        line(ax(-95), y, ax(146), y, DIM, 3)
        support(ax(-80), ax(80), y)
        for q in (-80, 0, 80):
            mid(ax(q), y + 78, f"{q:+}" if q else "0", 43, SOFT, font=MATH)
        z = ax(row["zmp"])
        marker(z, y, BLUE, r=18)
        if not reveal:
            mid(z, y - 71, "蓝点", 42, BLUE, True)
        if show_x:
            x = ax(row["x"])
            line(x, y - 81, x, y - 17, SOFT, 3, 0.8, [7, 7])
            dot(x, y - 81, 16, GOLD)
            txt(
                x + 56 if not i else x - 34,
                y - 103 if not i else y - 93,
                f"x = {row['x']:.2f}",
                42,
                GOLD,
                False,
                1,
                MATH,
            )
            if show_xi:
                xi = ax(row["xi"])
                col = TEAL if i else FIRE
                u = b.move(2 if not i else 4, 1.12)
                arrow(x + 20, y - 81, x + 20 + u * (xi - x - 20), y - 81, col, 5)
                if u >= 1:
                    marker(xi, y - 81, col, True, 18)
                    line(xi, y - 54, xi, y, col, 3, 0.8, [6, 7])
                    mid((x + xi) / 2, y - 113, "v / ω", 39, col, font=MATH)
                    txt(446, y - 51, f"v = {row['v']:.2f} mm/s", 43, FG, False, 0, MATH)
                    if b.i >= (3 if not i else 5):
                        txt(1498, y + 72, ("超出 38.61" if not i else "还能停住"), 48, col, True)
    if not reveal:
        txt(109, 313, "不换脚   ·   无新扰动", 38, TEAL)
    else:
        txt(109, 314, "用仿真真值复算", 41, SOFT)
        txt(510, 314, "ξ = x + v / ω", 41, TEAL, True, font=MATH)


def landing(b, key):
    is_land = key == "land"
    quiz = key == "quiz"
    if is_land:
        k = 65 + int(5 * b.move(1, 2.1))
    else:
        k = 80 if quiz or b.i < 1 else 81
    f = OLD[k]
    single = k < 70
    title(b.title, f"延迟组    /    {f['t']:.2f} s    /    mm")
    ax = lambda n: 602 + 5.02 * n
    y = 594
    side = "左脚单支撑" if single else "双脚支撑"
    txt(115, 318, side, 43, TEAL, True)
    if is_land:
        txt(531, 318, "右脚按计划在 1.40 s 落地", 39, SOFT)
    elif quiz:
        txt(501, 318, "保持当前支撑，不再引入扰动", 39, SOFT)
    else:
        txt(512, 318, "首次限幅" if k == 81 else "尚未限幅", 41, FIRE if k == 81 else SOFT, True)
    line(117, y, 1794, y, DIM, 3)
    support(ax(f["lo"]), ax(f["hi"]), y)
    for q in (-80, 0, 80, 200):
        mid(
            ax(q),
            y + 79,
            f"{q:+}" if q else "0",
            39,
            TEAL if q == f["hi"] else SOFT,
            True,
            font=MATH,
        )
    if is_land:
        for foot, x in (("左脚", 0), ("右脚", 120)):
            yy = y + 208
            u = ax(x)
            if foot == "右脚" and single:
                yy -= 38
            line(u - 315, yy, u + 315, yy, TEAL if foot == "左脚" or not single else DIM, 5)
            rect(u - 152, yy - 35, 304, 70, BG)
            mid(
                u,
                yy + 15,
                foot + ("悬空" if foot == "右脚" and single else "接地"),
                40,
                TEAL if yy == y + 208 else SOFT,
                True,
            )
    elif quiz:
        mid(
            960,
            813,
            "先找前界，再对照两个点" if b.t < b.cues[-1]["end"] else "只调脚底压力，能停住吗？",
            52,
            FG,
            True,
        )
        for j in range(3):
            dot(875 + 85 * j, 874, 9, TEAL if b.end - b.t >= 3 - j else DIM)
    else:
        for j, (label, col, v) in enumerate(
            [("请求", GOLD, f["cmd"]), ("执行", BLUE, f["zmp"]), ("捕获点", FIRE, f["xi"])]
        ):
            x = 160 + j * 552
            txt(x, 816, label, 44, col, True)
            txt(x + 155, 819, f"{v:.2f}", 59, FG, True, font=MATH)
    xi, z = ax(f["xi"]), ax(f["zmp"])
    col = TEAL if f["xi"] <= f["hi"] else FIRE
    line(xi, y - 120, xi, y, col, 3, 0.9, [6, 7])
    marker(xi, y - 142, col, True, 19)
    marker(z, y, BLUE, r=18)
    if is_land:
        mid(xi, y - 199, f"ξ  {f['xi']:.2f}", 48, col, True, font=MATH)
        mid(z, y - 68, f"p  {f['zmp']:.2f}", 46, BLUE, True, font=MATH)
    else:
        txt(xi - 43, y - 128, f"捕获点   {f['xi']:.2f}", 48, col, True, 1)
        txt(z - 59, y - 39, f"蓝点   {f['zmp']:.2f}", 48, BLUE, True, 1)
        if k == 81:
            arrow(ax(f["cmd"]), y + 4, z + 23, y + 4, GOLD, 5)
            line(ax(f["cmd"]), y + 7, ax(f["cmd"]), y - 29, GOLD, 3)


def score(b):
    title(b.title, "5 s 全程   /   251 个状态")
    txt(135, 328, "质心位置误差  /  mm", 40, SOFT)
    sx = lambda k: 213 + 3.72 * k
    sy = lambda e: 719 - 4.37 * e
    for value in (0, 20, 40, 60, 80):
        line(sx(0), sy(value), sx(250), sy(value), DIM, 2, 0.6)
        txt(180, sy(value) + 12, str(value), 32, SOFT, False, 1, MATH)
    for k in range(0, 251, 50):
        mid(sx(k), 814, f"{k // 50} s", 33, SOFT, font=MATH)
    line(sx(94), 385, sx(94), 752, SOFT, 2, 0.75, [9, 12])
    txt(sx(94) + 20, 411, "1.88 s 同一扰动", 37, SOFT)
    for i, (label, col, rows) in enumerate([("延迟组", FIRE, OLD), ("修复组", TEAL, NEW)]):
        if i == 1 and b.i < 3:
            break
        last = int(b.move(i * 3, 2.5) * 250)
        points = [(sx(k), sy(f["x"] - f["ref"])) for k, f in enumerate(rows[: last + 1])]
        path(points, col, 6)
        dot(*points[-1], 10, col)
        txt(687 + i * 233, 328, label, 39, col, True)
    txt(1237, 339, "延迟组终点误差", 38, SOFT)
    txt(1233, 438, "0.10 mm", 65, FG, True, font=MATH)
    if b.i >= 1:
        line(1238, 488, 1800, 488, DIM, 2)
        txt(1233, 568, "均方根误差  /  限幅率", 39, SOFT)
        if b.i >= 2:
            formula(1234, 659, "31.04 mm   /   16%", 51, FIRE)
        if b.i >= 3:
            formula(1234, 750, "  0.82 mm   /     0%", 51, TEAL)
        txt(1231, 847, "本例上限    10 mm   /   5%", 41, SOFT)


def references(b):
    title(b.title, "完整题名与链接见 SOURCES.md")
    for i, (author, paper, why) in enumerate(outro.refs):
        x = 116 + 883 * (i // 3)
        y = 330 + 207 * (i % 3)
        txt(x, y, author, 41, TEAL, True)
        txt(x, y + 61, paper, 36, FG)
        txt(x, y + 119, why, 34, SOFT)
        if i % 3 != 2:
            line(x, y + 154, x + 764, y + 154, DIM, 2, 0.52)


def draw(n, scene, t):
    key = scene["name"]
    b = Beat(scene, t)
    c.set_source_surface(BASE)
    c.paint()
    header(n, b.local, b.end - scene["start"])
    if key in ("intro", "contact", "end"):
        g1(b, key)
    elif key in ("pressure", "balance"):
        pressure(b, key)
    elif key in ("model", "force", "brake"):
        mechanics(b, key)
    elif key in ("question", "compare"):
        compare(b, key)
    elif key in ("land", "quiz", "clip"):
        landing(b, key)
    else:
        {
            "capture": capture,
            "stop": stop,
            "delay": delay,
            "plan": planning,
            "score": score,
            "refs": references,
        }[key](b)
    # 幕间短淡入，标题和字幕独立于动画。
    if n and b.local < 0.22:
        rect(0, 102, W, 820, BG, (1 - ease(b.local / 0.22)) * 0.85)
    for q in b.cues:
        if q["start"] <= t < q["end"]:
            caption(q["text"])
            break
    canvas.flush()


def proof(scenes):
    from PIL import Image

    out = CACHE / "proof"
    out.mkdir(exist_ok=True)
    for i, s in enumerate(scenes):
        for j, q in enumerate(s["cues"]):
            t = q["end"] - 0.13
            draw(i, s, t)
            img = Image.frombytes("RGB", (W, H), bytes(canvas.get_data()), "raw", "BGRX")
            img.resize((960, 540), Image.LANCZOS).save(
                out / f"{i:02}-{j}-{s['name']}.jpg", quality=94
            )
    print(out)


def encode(scenes, reuse):
    args = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr0",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(PREVIEW / "l41.mp4" if reuse else CACHE / "mix.wav"),
        *([] if reuse else ["-f", "ffmetadata", "-i", str(CACHE / "chapters.txt")]),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map_metadata",
        "1" if reuse else "2",
        "-map_chapters",
        "1" if reuse else "2",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "22",
        "-g",
        "50",
        "-threads",
        "6",
        "-c:a",
        *(["copy"] if reuse else ["aac", "-b:a", "112k"]),
        "-movflags",
        "+faststart",
        str(CACHE / "encoded.mp4"),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for i, s in enumerate(scenes):
            print(i, s["name"], s["start"], flush=True)
            for frame in range(round(s["start"] * FPS), round(s["end"] * FPS)):
                draw(i, s, frame / FPS)
                process.stdin.write(canvas.get_data())
    if process.returncode:
        raise RuntimeError(f"ffmpeg 退出码 {process.returncode}")
    (CACHE / "encoded.mp4").replace(PREVIEW / "l41.mp4")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--proof", action="store_true", help="每句末尾抽一帧，输出到 cache/proof")
    args.add_argument("--reuse", action="store_true", help="复用评审版音轨、章节及 VTT，只重绘画面")
    opt = args.parse_args()
    CACHE.mkdir(exist_ok=True)
    if opt.reuse:
        from verify import preview_timeline

        plan = preview_timeline()
    else:
        plan = json.loads((CACHE / "timeline.json").read_text())
    assert [s["name"] for s in plan] == [s[0] for s in scenes]
    BASE = backdrop()
    canvas = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(canvas)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    if opt.proof:
        proof(plan)
    else:
        encode(plan, opt.reuse)
