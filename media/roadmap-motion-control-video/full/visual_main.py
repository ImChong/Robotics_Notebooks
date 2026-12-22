"""从教室到桌边。步行和抓放的最终对照直接读取同一次回放的事件。"""

import math
import sys
from functools import lru_cache

from catalog import ROOT

sys.path.insert(0, str(ROOT.parents[2]))
from examples.roadmap import run, walk  # noqa: E402
from examples.roadmap.manipulation import GOAL_X, SCENE, run_task  # noqa: E402

sys.path.pop(0)


def ramp(t, a, b):
    u = max(0, min(1, (t - a) / (b - a)))
    return u * u * (3 - 2 * u)


def box(d, x, y, label, col="accent", w=196, active=True, size=38):
    d.rect(x - w / 2, y - 43, w, 86, "soft" if active else "bg", col if active else "line", 3)
    d.text(x, y, label, size, col if active else "muted", True, limit=w - 16)


def claw(d, x, y, w=44):
    d.line(x, 97, x, y - 71, "ink", 9)
    d.poly(
        [(x - w, y + 13), (x - w, y - 71), (x + w, y - 71), (x + w, y + 13)], stroke="ink", width=9
    )


def mission(d, t):
    # 机器人与目标同框，明确区分门口、障碍和目标区。
    d.robot("hero", min(t * 158, 119), -25, 9, 348, 425)
    d.line(45, 413, 805, 413, "line", 4)
    d.rect(302, 301, 112, 112, "orange")
    d.poly([(302, 301), (328, 272), (440, 272), (414, 301)], "soft", "orange")
    d.poly([(414, 301), (440, 272), (440, 383), (414, 413)], "alt", "orange")
    d.rect(474, 237, 321, 16, "muted")
    for x in (490, 758):
        d.rect(x, 250, 14, 163, "muted")
    d.rect(503, 185, 52, 52, "red")
    d.rect(580, 185, 52, 52, "accent")
    d.rect(667, 161, 103, 76, None, "green", 5)
    d.text(520, 65, "把红方块放进绿框", 42, "ink", True)
    d.arrow(528, 155, 528, 112, "red", 5)
    d.arrow(528, 112, 716, 112, "green", 5)
    d.arrow(716, 112, 716, 149, "green", 5)
    for x, label, c in [(147, "门口", "ink"), (360, "箱子", "orange"), (632, "桌边", "green")]:
        d.text(x, 464, label, 35, c, True)


def entry(d, j, t):
    if j == 0:
        mission(d, t)
    elif j == 1:
        for k, (name, col) in enumerate(
            [("绕开箱子", "accent"), ("拿起红块", "red"), ("放进绿框", "green")]
        ):
            x = 151 + k * 265
            d.rect(x - 119, 81, 238, 283, "alt", "line")
            if k == 0:
                d.rect(x - 31, 215, 83, 70, "orange")
                d.poly([(x - 67, 325), (x - 65, 168), (x + 83, 168)], stroke="accent", width=6)
                d.arrow(x + 55, 168, x + 85, 168)
            else:
                d.line(x - 86, 313, x + 86, 313, "muted", 4)
                y = 283 - 95 * (ramp(t, 0.25, 0.55) if k == 1 else 1 - ramp(t, 0.58, 0.9))
                if k == 2:
                    d.rect(x - 62, 224, 124, 89, "bg", "green", 4)
                d.rect(x - 30, y - 30, 60, 60, "red")
                claw(d, x, y, 36 + (19 * ramp(t, 0.8, 0.92) if k == 2 else 0))
            d.text(x, 428, name, 38, col, True)
    elif j == 2:
        for k, (tag, meaning, label) in enumerate(
            [("L", "知识章节", "单脚怎样站稳"), ("M", "动手练习", "让机器人迈步")]
        ):
            y = 157 + 201 * k
            c = "accent" if k == 0 else "green"
            d.rect(57, y - 76, 727, 152, "soft" if (t < 0.52) == (k == 0) else "alt")
            d.text(138, y, tag, 87, c, True)
            d.line(223, y - 45, 223, y + 45, "line", 3)
            d.text(343, y, meaning, 39, c, True)
            d.text(608, y, label, 39, "ink", True)
    else:
        d.robot("hero", min(119, max(0, (t - 0.15) * 206)), 0, 28, 400, 437)
        for i, (tag, label) in enumerate(
            [("L4.1", "学站稳的原理"), ("M05", "练习走一步"), ("T3", "在仿真里验证")]
        ):
            y = 110 + i * 151
            d.text(467, y, tag, 36, "accent", True)
            d.text(660, y, label, 38, "ink", True)
            if i < 2:
                d.line(410, y + 72, 790, y + 72, "line", 2)


def route(d, j, t):
    if j == 0:
        for k in range(2):
            x = 218 + 404 * k
            u = ramp(t, 0.15, 0.52)
            h = 328 - u * 148
            d.line(x - 161, 365, x + 161, 365, "muted", 4)
            d.rect(x - 37, h - 37 if k == 0 else 291, 74, 74, "red")
            claw(d, x if k == 0 else x + 105, h)
            d.text(x, 440, ("一起抬起", "留在桌面")[k], 42, ("green", "red")[k], True)
        d.line(420, 69, 420, 460, "line", 3)
    elif j == 1:
        d.robot("piper", 62 + 10 * ramp(t, 0.63, 0.99), 0, 0, 425, 460)
        d.rect(325, 369, 57, 58, "red")
        d.rect(413, 369, 57, 58, "accent")
        d.line(52, 428, 500, 428, "muted", 4)
        for i, s in enumerate(["相机拍照", "程序判断", "电机转动"]):
            box(d, 660, 93 + i * 158, s, "accent", 236, t >= i / 3)
            if i < 2:
                d.arrow(660, 140 + i * 158, 660, 199 + i * 158, "muted", 4)
    elif j == 2:
        x = 620 - 350 * ramp(t, 0.05, 0.34) + 150 * ramp(t, 0.39, 0.58)
        d.line(67, 381, 775, 381, "ink", 4)
        d.rect(384, 309, 72, 72, "red")
        d.line(420, 83, 420, 300, "green", 4, True)
        claw(d, x, 258, 56)
        if t < 0.4:
            d.arrow(620, 147, 270, 147, "orange", 5)
        elif t < 0.62:
            d.arrow(270, 147, 420, 147, "accent", 5)
        d.text(420, 448, "往左挪过头" if t < 0.39 else "看清偏差，往右修正", 39, "ink", True)
    else:
        room(d, 3, t)


def room(d, j, t):
    if j == 4:
        d.rect(87, 165, 666, 183, "alt", "line", 4)
        d.rect(537, 226, 62, 62, "red")
        for x, y, sgn, name in [(420, 409, 1, "你"), (420, 100, -1, "机器人")]:
            d.dot(x, y, 33, "ink")
            d.arrow(x, y, x, y - sgn * 54, "accent", 6)
            d.arrow(x + sgn * 58, y, x + sgn * 280, y, "accent", 7)
            d.text(x - sgn * 141, y, name, 36, "ink", True)
            d.text(x + sgn * 184, y - 42, "右边", 34, "accent", True)
        return
    d.rect(57, 55, 726, 395, "alt", "line", 3)
    for i in range(1, 7):
        d.line(57 + i * 104, 55, 57 + i * 104, 450, "line", 1)
    for i in range(1, 4):
        d.line(57, 55 + i * 99, 783, 55 + i * 99, "line", 1)
    d.rect(355, 211, 152, 162, "orange")
    d.text(431, 291, "箱子", 36, "on", True)
    d.rect(626, 85, 117, 44, "green")
    d.text(686, 181, "桌边", 35, "green", True)
    a, b, c = (147, 358), (218, 137), (628, 137)
    if j <= 1:
        if j == 1:
            u = ramp(t, 0.16, 0.86)
            d.poly([a, (105, 236), (214, 117), (270, 220), a], stroke="muted", width=4)
            x = 147 - 44 * math.sin(u * math.tau) + 125 * math.sin(u * math.pi) ** 2
            y = 358 - 236 * math.sin(u * math.pi) ** 2
            a = (x, y)
        for i, k in enumerate(((57, 55), (355, 211), (355, 373), (57, 450))):
            if t > i * 0.11:
                d.line(*a, *k, "accent", 3, True)
    else:
        if j == 2 and t < 0.47:
            d.line(*a, *c, "red", 5, True)
            d.text(412, 97, "直走会撞箱子", 33, "red", True)
        else:
            d.poly([a, b, c], stroke="accent", width=7)
            d.arrow(540, 137, 630, 137, "accent", 7)
            d.text(418, 96, "计划路线", 33, "accent", True)
        if j == 3:
            u = ramp(t, 0.09, 0.93)
            path = [(147, 358), (199, 276), (289, 212), (301, 149), (392, 137), (538, 137)]
            d.poly(path[: max(2, 1 + round(5 * u))], stroke="orange", width=6)
            d.text(252, 330, "实际", 32, "orange", True)
    d.dot(*a, 14, "accent")
    d.text(148, 409, "门口", 34, "ink", True)


def balance(d, j, t):
    if j == 0:
        for k in range(2):
            x = 160 + 413 * k
            v = ramp(t, 0.27, 0.8) * (43 + 79 * k)
            d.line(x - 128, 386, x + 202, 386, "line", 4)
            d.rect(x - 54, 369, 108, 17, "green")
            d.line(x, 369, x + v, 158, "ink", 9)
            d.dot(x + v, 158, 32, "orange" if k else "accent")
            d.arrow(x + v, 106, x + v + 58 + 74 * k, 106, "orange" if k else "accent", 6)
            d.text(x, 446, "快走" if k else "慢走", 42, "ink", True)
        d.text(410, 46, "同一个起点", 34, "muted", True)
    elif j == 1:
        d.robot("feet", 35, 0, 11, 429, 477)
        d.rect(443, 316, 340, 29, "soft", "green", 4)
        f = ramp(t, 0.48, 0.84)
        for x, h in ((464, 180 - 130 * f), (762, 50 + 130 * f)):
            d.arrow(x, 309, x, 307 - h, "muted", 6)
        x = 464 + (50 + 130 * f) * 298 / 230
        d.dot(x, 330, 16, "accent")
        d.text(614, 62, "脚底受力示意", 37, "ink", True)
        d.text(469, 402, "脚跟", 35, "ink", True)
        d.text(756, 402, "前掌", 35, "ink", True)
    elif j == 2:
        x = 414 + 158 * ramp(t, 0.62, 0.89)
        d.line(119, 411, 742, 411, "line", 4)
        d.rect(194, 393, 469, 19, "green")
        d.dot(x, 393, 17, "accent")
        d.line(x, 393, 450, 170, "ink", 8)
        d.line(450, 173, 450, 393, "muted", 3, True)
        d.dot(450, 170, 33, "orange")
        d.text(577, 172, "质心", 37, "orange", True)
        d.arrow(450, 162, 450 + (450 - x) * 0.51, 53, "green", 6)
        d.arrow(450, 90, 450 + (450 - x) * 0.51, 90, "red", 5)
        d.text(244, 88, "地面推力", 34, "green", True)
        d.text(429, 462, "压力中心移到质心前面", 36, "accent", True)
    elif j == 3:
        d.line(80, 350, 785, 350, "line", 5)
        d.rect(174, 301, 465, 43, "soft", "green", 4)
        d.text(405, 405, "脚底能支撑的范围", 37, "green", True)
        for x in (197, 616):
            d.arrow(x, 299, x, 157, "ink", 8)
        d.dot(407, 321, 18, "accent")
        d.text(404, 76, "两边的作用刚好抵消", 37, "ink", True)
        for sign in (-1, 1):
            pts = [
                (407 + sign * (138 - 80 * math.sin(a)), 242 - 80 * math.cos(a))
                for a in [k * 0.083 for k in range(15)]
            ]
            d.poly(pts, stroke="orange", width=5)
            d.arrow(*pts[-5], *pts[-1], "orange", 5)
        if t > 0.67:
            d.dot(728, 321, 17, "red")
            d.text(723, 251, "超出", 35, "red", True)
    elif j in (4, 5):
        multiply = math.sqrt(1 / walk.W2)
        length = walk.HALF_FOOT * 100
        d.text(419, 50, "捕获点  =  当前位置  +  速度 × 时间", 36, "ink", True)
        for k, v in enumerate([14, 42]):
            y = 174 + k * 171
            c = "accent" if k == 0 else "orange"
            d.rect(79, y - 15, 2 * length * 29, 30, "soft", "green", 3)
            d.line(311, y - 38, 311, y + 38, "ink", 4)
            d.text(95, y - 54, "慢走" if k == 0 else "快走", 33, c, True)
            d.text(543, y + 53, "脚尖", 30, "green", True)
            pos = 311 + 29 * (v * multiply) * ramp(t, 0.1 + 0.26 * k, 0.42 + 0.26 * k)
            d.arrow(311, y, pos, y, c, 7)
            d.dot(pos, y, 15, c)
            d.text(
                pos, y - 54, (f"约 {round(v * multiply)} 厘米" if j == 5 else "捕获点"), 34, c, True
            )
        d.text(
            420, 463, "脚心到脚尖 8 厘米" if j == 5 else "快走时，需要更靠前的支撑", 35, "ink", True
        )
    else:
        d.robot("feet", 42 + 67 * ramp(t, 0, 0.44), 0, 20, 440, 448)
        for i, w in enumerate((137, 283)):
            y = 151 + 206 * i
            d.text(610, y - 65, "左脚支撑" if i == 0 else "两脚支撑", 34, "ink", True)
            d.rect(466, y, w, 32, "soft", "green", 4)
            d.dot(642, y + 16, 15, "orange")
        d.text(610, 458, "前后范围示意", 32, "muted")


@lru_cache(None)
def replay(fault):
    rows, _ = run.evaluate(walk.FEEDBACK, 10, "repaired")
    return run_task([f["x_m"] for f in rows], fault=fault, command="把红色物体放入目标区")


def final(d, j, t):
    if j in (0, 5):
        if j == 0:
            mission(d, t)
        else:
            d.rect(553, 215, 145, 125, "soft", "green", 4)
            x = 200 + 425 * ramp(t, 0.33, 0.76)
            h = 305 - 141 * (ramp(t, 0.14, 0.32) - ramp(t, 0.76, 0.87))
            d.rect(x - 34, h - 34, 68, 68, "red")
            d.rect(345, 271, 68, 68, "accent")
            d.line(60, 340, 782, 340, "muted", 5)
            claw(d, x, h - 81 * ramp(t, 0.9, 1), 40 + 17 * ramp(t, 0.8, 0.9))
            d.text(623, 405, "红块留在框里", 38, "green", True)
        return
    if j == 4:
        for row, (name, cols) in enumerate(
            [
                ("正常完成", ["green"]),
                ("纠正后完成", ["red", "green"]),
                ("请人接手", ["red", "red"]),
            ]
        ):
            y = 105 + 144 * row
            d.text(181, y, name, 38, "ink", True)
            for i, col in enumerate(cols):
                if i:
                    d.arrow(503, y, 571, y, "muted", 5)
                box(
                    d,
                    401 + i * 270,
                    y,
                    "拿到" if col == "green" else "抓空",
                    col,
                    179,
                    t > 0.12 * row + 0.1 * i,
                )
        return
    result = replay(("none", "once", "always")[j - 1])
    events = result["events"]
    progress = ramp(t, 0.07, 0.91) * (len(events) - 1)
    xx = lambda a: 123 + 1990 * (a - 0.30)
    pos = SCENE[0][1], 0
    hand = SCENE[0][1], 0.1
    width = 51
    for i, e in enumerate(events):
        if i > progress + 1:
            break
        if e["event"] == "move":
            hand = tuple(x + (y - x) * ramp(progress, i - 1, i) for x, y in zip(hand, e["gripper"]))
            if e["holding"] == 0:
                pos = hand
        if e["event"] in ("release", "grasp") and progress >= i:
            width = 31 if e["closed"] else 51
    x = xx(GOAL_X)
    d.rect(x - 50, 280, 100, 80, "soft", "green", 4)
    d.line(55, 360, 788, 360, "muted", 3)
    d.text(x, 429, "目标区", 34, "green", True)
    d.text(74, 54, "桌边回放", 33, "muted", True, "left")
    d.rect(xx(SCENE[1][1]) - 25, 310, 50, 50, "accent")
    d.rect(xx(pos[0]) - 25, 310 - pos[1] * 1180, 50, 50, "red")
    claw(d, xx(hand[0]), 335 - hand[1] * 1180, width)
    if t > 0.91:
        d.text(
            664,
            54,
            "成功" if result["success"] else "请求接管",
            36,
            "green" if result["success"] else "red",
            True,
        )


def draw(d, n, j, t):
    {1: entry, 2: route, 3: room, 9: balance, 24: final}[n](d, j, t)
