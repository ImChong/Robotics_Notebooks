"""开场、项目导航、技术栈全景和综合项目的演示。"""

import sys
from functools import lru_cache

from catalog import PILOT

sys.path.insert(0, str(PILOT))
import replay  # noqa: E402

from examples.roadmap.manipulation import run_task  # noqa: E402


@lru_cache(None)
def records():
    return replay.load()


def box(d, x, y, label, col="accent", w=196, active=True, size=38):
    d.rect(x - w / 2, y - 43, w, 86, "soft" if active else "bg", col if active else "line", 3)
    d.text(x, y, label, size, col if active else "muted", True, limit=w - 15)


def graph(d, t, rows):
    for k, items in enumerate(rows):
        y = 250 + (k - (len(rows) - 1) / 2) * 144
        for i, label in enumerate(items):
            x = 420 + (i - (len(items) - 1) / 2) * 271
            if i:
                d.arrow(x - 156, y, x - 113, y, "muted", 4)
            box(
                d,
                x,
                y,
                label,
                ["accent", "green", "violet"][k % 3],
                219,
                t >= (i / len(items)) - 0.02,
                39,
            )


def errors(d, t, compare):
    series = records()
    d.text(32, 49, "质心位置误差 / mm", 35, "ink", True, "left")
    d.text(802, 49, "延迟  /  修复" if compare else "延迟组", 33, "muted", False, "right")

    def xy(i, e):
        return 86 + 2.84 * i, 391 - e * 3.56

    for e in [0, 20, 40, 60, 80]:
        y = xy(0, e)[1]
        d.line(86, y, 796, y, "line", 2)
        d.text(49, y, str(e), 30, "muted")
    for i in range(6):
        d.text(xy(50 * i, 0)[0], 461, str(i) + " s", 32, "muted")
    for key, col in [("delayed", "orange"), ("repaired", "green")]:
        if key == "repaired" and not compare:
            break
        take = min(251, 2 + int(335 * t)) if not compare or key == "repaired" else 251
        pts = [xy(i, f["x"] - f["ref"]) for i, f in enumerate(series[key][:take])]
        d.poly(pts, stroke=col, width=6)
        d.dot(*pts[-1], 10, col)


def entry(d, j, t):
    if j == 0:
        d.robot("hero", min(118, round(t * 188)), 0, 0, 470, 490)
        d.text(571, 125, "终点误差", 38, "muted", True)
        d.text(570, 218, "0.10 mm", 78, "accent", True)
        d.line(374, 292, 766, 292, "line", 3)
        d.text(569, 365, "未通过" if t > 0.28 else "通过了吗？", 51, "red", True)
        d.text(580, 451, "平面步行教学实验", 31, "muted")
    elif j in (1, 5):
        errors(d, t, j == 5)
    elif j == 2:
        d.text(420, 59, "每一格代表一拍", 37, "ink", True)
        old = records()["delayed"][:-1]
        for i, f in enumerate(old):
            col = "orange" if f["zmp"] != f["cmd"] else "accent"
            d.rect(
                63 + i % 25 * 29,
                117 + i // 25 * 25,
                23,
                19,
                col if i <= min(250, t * 390) else "line",
            )
        d.text(420, 443, "40 次限幅  /  250 次调整", 42, "orange", True)
    elif j == 3:
        for i, val in enumerate((0.84, 1.0)):
            y = 126 + i * 224
            end = 125 + round((val - 0.8) / 0.02) * 58
            d.text(70, y - 65, "采样" if not i else "控制", 35, "muted", True, "left")
            d.line(125, y, 705, y, "line", 4)
            for k in range(11):
                d.dot(125 + 58 * k, y, 8, "muted")
            d.dot(end, y, 18, "accent" if i else "orange")
            d.text(end, y + 63, f"{val:.2f} s", 40, "accent" if i else "orange", True)
        d.arrow(686, 324, 269, 164, "orange")
        d.text(563, 180, "八拍", 42, "orange", True)
    else:
        d.text(51, 54, "01   保存一次失败", 37, "accent", True, "left")
        cmds = [
            "python3 examples/roadmap/run.py " + chr(92),
            "  --out runs/roadmap/first",
            "python3 examples/roadmap/run.py " + chr(92),
            "  --replay runs/roadmap/first/failure.json " + chr(92),
            "  --out runs/roadmap/first",
        ]
        for i, s in enumerate(cmds):
            y = 134 + i * 59 + (98 if i > 1 else 0)
            d.text(52, y, s, 32, "ink", False, "left", 742, mono=True)
        d.text(51, 278, "02   按记录重放", 37, "accent", True, "left")


def route(d, j, t):
    if j == 1:
        graph(
            d,
            t,
            [
                ["L4.1", "捕获点", "讲清原理"],
                ["M05", "规划步行", "交付实现"],
                ["T3", "扰动回归", "提供证据"],
            ],
        )
    elif j == 2:
        graph(d, t, [["M00", "M01", "M02"], ["M03", "M04", "M05"]])
        d.rect(261, 290, 46, 75, "bg")
        d.poly([(691, 222), (691, 250), (149, 250), (149, 272)], stroke="muted", width=3)
        d.arrow(149, 250, 149, 276, "muted")
        d.arrow(420, 250, 420, 276, "muted")
    elif j == 3:
        box(d, 131, 246, "M01")
        for y, name in [(115, "M02 → M04"), (369, "M06")]:
            d.arrow(235, 246, 296, y, "muted")
            box(d, 424, y, name, "green", 237, t > 0.1)
            d.arrow(555, y, 603, 246, "muted")
        box(d, 708, 246, "M07", "accent", 192, t > 0.5)
    elif j == 4:
        for i, s in enumerate(["M03  观测记录", "M04  反馈记录", "一条闭环基线"]):
            y = 106 + i * 148
            box(d, 245, y, s, "accent", 362, t >= 0.2 * i)
            d.arrow(440, y, 571, 254, "muted", 4)
        box(d, 683, 254, "M08", "green", 200, t > 0.55)
    elif j == 5:
        for i, v in enumerate(("能解释", "可复跑", "做仿真", "做实测", "做研究")):
            x = 112 + i * 154
            h = 70 + i * 64
            d.rect(x - 53, 396 - h, 106, h, "accent" if i / 5 <= t else "soft")
            d.text(x, 396 - h + 36, f"T{i + 1}", 35, "on" if i / 5 <= t else "muted", True)
            d.text(x, 453, v, 35, "ink", True)
    elif j == 6:
        graph(
            d,
            t,
            [
                ["一条分支", "扰动回归", "T3"],
                ["两线对照", "部署验证", "M12"],
                ["视觉抓放", "指令动作", "预测决策"],
            ],
        )
    else:
        d.robot("piper", 62 + 10 * t, 0, 0, 425, 440)
        d.rect(325, 369, 57, 58, "red")
        d.rect(413, 369, 57, 58, "accent")
        d.line(52, 428, 500, 428, "muted", 4)
        for i, s in enumerate(["看见目标", "决定动作", "反馈执行"]):
            box(d, 660, 84 + i * 158, s, "accent", 235, t >= i / 3)
            if i < 2:
                d.arrow(660, 130 + i * 158, 660, 189 + i * 158, "muted", 4)


def stack(d, j, t):
    if j == 0:
        d.robot("hero", 18 + 40 * t, 10, 4, 445, 479)
        d.rect(445, 280, 157, 157, "orange")
        d.poly([(445, 280), (484, 242), (641, 242), (602, 280)], "soft", "orange")
        d.poly([(602, 280), (641, 242), (641, 399), (602, 437)], "alt", "orange")
        d.line(58, 440, 787, 440, "line", 4)
        d.text(533, 170, "障碍物", 40, "orange", True)
    elif j in (1, 2, 5, 6):
        d.rect(70, 48, 701, 398, "alt", "line", 3)
        for i in range(1, 7):
            d.line(70 + 100 * i, 48, 70 + 100 * i, 446, "line", 1)
        for i in range(1, 4):
            d.line(70, 48 + 100 * i, 771, 48 + 100 * i, "line", 1)
        d.rect(356, 200, 147, 165, "orange")
        d.text(430, 280, "箱子", 35, "on", True)
        d.dot(163, 345, 14, "accent")
        d.text(165, 405, "起点", 32, "ink", True)
        d.dot(670, 128, 14, "green")
        d.text(669, 184, "桌边", 34, "green", True)
        if j == 1:
            for x, y in ((70, 48), (356, 200), (356, 365), (70, 446)):
                d.line(163, 345, x, y, "accent", 3, True)
        else:
            pts = [(163, 345), (234, 128), (670, 128)]
            d.poly(pts, stroke="accent", width=7)
            d.text(415, 84, "规划路径", 33, "accent", True)
            if j > 2 and t > 0.35:
                d.poly(
                    [(163, 345), (227, 318), (288, 244), (343, 149), (670, 128)],
                    stroke="red",
                    width=5,
                )
                d.text(251, 251, "实际", 33, "red", True)
    elif j == 3:
        graph(d, t, [["跟踪路径", "给出速度", "安排脚步"], ["关节目标", "反馈调节", "电机输出"]])
    else:
        graph(d, t, [["采样", "读取", "生效"], ["0.84 s", "1.00 s", "查执行表"]])


def final(d, j, t):
    if j <= 3:
        fault = ["none", "none", "once", "always"][j]
        result = run_task([0.24], fault=fault)
        seq = result["events"]
        count = min(len(seq), 2 + int(t * len(seq) * 1.18))
        pos = (0.36, 0)
        hand = (0.36, 0.1)
        for e in seq[:count]:
            if e["event"] == "move":
                hand = e["gripper"]
                if e["holding"] == 0:
                    pos = hand
        xx = lambda a: 123 + 1990 * (a - 0.30)
        u, v = xx(hand[0]), 326 - hand[1] * 1180
        d.rect(xx(0.555), 360, xx(0.605) - xx(0.555), 16, "green")
        d.line(55, 360, 788, 360, "muted", 3)
        d.text(xx(0.58), 423, "目标区", 34, "green", True)
        d.text(96, 56, "二维脚本  /  事件回放", 32, "muted", True, "left")
        d.rect(xx(0.45) - 25, 310, 50, 50, "accent")
        d.rect(xx(pos[0]) - 25, 310 - pos[1] * 1180, 50, 50, "red")
        d.poly(
            [(u - 36, v + 16), (u - 36, v - 57), (u + 36, v - 57), (u + 36, v + 16)],
            stroke="ink",
            width=8,
        )
        d.line(u, 104, u, v - 57, "ink", 8)
        if count == len(seq):
            d.text(
                672,
                56,
                "成功" if result["success"] else "请求接管",
                36,
                "green" if result["success"] else "red",
                True,
            )
    elif j == 4:
        graph(d, t, [["定位偏差", "抓取偏离", "核验失败"], ["改定位", "改控制", "改恢复"]])
    elif j == 5:
        graph(d, t, [["论文", "代码", "评测"], ["固定初态", "替换一项", "复跑比较"]])
    else:
        d.text(420, 62, "连续回放同一个物体", 40, "ink", True)
        for i in range(3):
            x = 64 + 245 * i
            d.rect(x, 144, 219, 218, "alt", "line")
            d.rect(x + 25, 215, 107, 98, "soft", "green", 3)
            d.rect(x + 50 + i * 55, 240, 46, 46, "red")
            d.text(
                x + 109,
                419,
                ["已入区", "滑出中", "已离开"][i],
                37,
                ["green", "orange", "red"][i],
                True,
            )


def draw(d, n, j, t):
    {1: entry, 2: route, 3: stack, 24: final}[n](d, j, t)
