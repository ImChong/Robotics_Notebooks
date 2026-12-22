"""L0–L4.4 理论示意与按公式复算的轨迹。d 的坐标为 840 × 510。"""

from functools import lru_cache
from math import cos, pi, sin, sqrt


def ramp(t, start=0, end=1):
    return min(1, max(0, (t - start) / (end - start)))


def note(d, s, y=461, color="ink"):
    d.text(420, y, s, 38, color, True, limit=796)


def arc(d, x, y, r, a, b, c="accent", head=True):
    pts = [
        (x + r * cos(a + (b - a) * i / 32), y - r * sin(a + (b - a) * i / 32)) for i in range(33)
    ]
    d.poly(pts, None, c, 5)
    if head and abs(b - a) * r > 30:
        d.arrow(*pts[-5], *pts[-1], c, 6)


def rod(d, a, b, c="accent"):
    d.line(*a, *b, c, 16)
    for p in [a, b]:
        d.dot(*p, 13, "bg", c, 6)


def ruler(d, x0, y, dx, n, unit):
    d.line(x0, y, x0 + n * dx, y, "muted", 3)
    for k in range(n + 1):
        x = x0 + k * dx
        d.line(x, y, x, y + 16, "muted", 3)
        d.text(x, y + 42, str(k * unit), 32, "muted")


def panel(d, x, y, s, w=180, c="accent"):
    d.rect(x - w / 2, y - 38, w, 76, "soft", c, 3)
    d.text(x, y, s, 38, c, True, limit=w - 20)


def path(d, labels, t, y=226):
    for i, (x, s) in enumerate(zip((144, 420, 696), labels)):
        if i:
            d.arrow(x - 157, y, x - 119, y, "accent" if t >= i / 3 else "line", 6)
        panel(d, x, y, s, 216, "accent" if t >= i / 3 else "muted")


def axes(d, x, y, r):
    d.arrow(x, y, x + r, y, "accent", 5)
    d.arrow(x, y, x, y - r, "green", 5)
    d.dot(x, y, 8, "ink")


def grid(d):
    for x in range(132, 790, 151):
        d.line(x, 79, x, 403, "line", 2)
    for y in (104, 255, 406):
        d.line(60, y, 795, y, "line", 2)
    d.arrow(54, 255, 805, 255, "muted", 3)
    d.arrow(132, 415, 132, 45, "muted", 3)
    for i in range(3):
        d.text(132 + i * 151, 292, str(i), 32, "muted")


def geometry(d, j, t):
    if j == 0:
        d.robot("piper", 0, 0, 0, 472, 446)
        x = 590 + 77 * ramp(t, 0.6, 1)
        d.line(485, 155, 780, 155, "line")
        d.line(485, 316, 780, 316, "line")
        d.arrow(x - 82, 289, x + 71, 177, "accent", 8)
        d.dot(x - 82, 289, 12, "red")
        d.text(653, 107, "朝向", 37, "accent", True)
        d.text(618, 367, "标记点", 37, "red", True)
        note(d, "PiPER 模型   ·   平面示意")
    elif j in (1, 2, 4):
        grid(d)
        a = pi / 2 * ramp(t, 0.32, 0.7) if j == 1 else pi / 2
        x = 0 if j == 1 else 302 * ramp(t, 0.10, 0.56)
        if j == 4:
            x = 302 * (1 - ramp(t, 0.12, 0.36))
            a = pi / 2 * (1 - ramp(t, 0.4, 0.69))
        if j in (1, 4):
            arc(d, 132, 255, 151, 0, pi / 2, "line", False)
        if j in (2, 4):
            d.line(132, 104, 434, 104, "orange", 3, True)
            d.line(132, 255, 132, 104, "line", 6, True)
        u, v = 132 + x + 151 * cos(a), 255 - 151 * sin(a)
        d.arrow(132 + x, 255, u, v, "accent", 8)
        d.dot(132 + x, 255, 10, "ink")
        d.dot(u, v, 11, "red")
        d.text(630, 110, f"点  ({(u - 132) / 151:.1f}, {(255 - v) / 151:.1f})", 35, "red", True)
        d.text(630, 360, f"方向  ({cos(a):.1f}, {sin(a):.1f})", 34, "accent", True, limit=330)
        note(
            d,
            {1: "固定原点  ·  逆时针转动", 2: "箭尖 − 箭尾 = 方向向量", 4: "先退两格，再反向旋转"}[
                j
            ],
        )
    elif j == 3:
        note(d, "平面齐次变换", 56)
        # 二维旋转 90°，沿横轴平移 2 格。
        w = 1 if t < 2 / 3 else 0
        for k, m in enumerate((["0", "−1", "2"], ["1", "0", "0"], ["0", "0", "1"])):
            y = 155 + 86 * k
            for i, v in enumerate(m):
                d.rect(63 + 82 * i, y - 39, 79, 78, "soft" if i < 2 else "alt")
                d.text(103 + i * 82, y, v, 44, "orange" if i == 2 else "accent", True)
            d.text(451, y, ["1", "0", str(w)][k], 44, "orange" if k == 2 else "ink", True)
            d.text(691, y, [str(2 * w), "1", str(w)][k], 44, "green", True)
        for x, width in ((55, 263), (392, 118), (632, 118)):
            for xx, s in [(x, 1), (x + width, -1)]:
                d.poly(
                    [(xx + 13 * s, 111), (xx, 111), (xx, 371), (xx + 13 * s, 371)], None, "muted", 3
                )
        d.text(356, 240, "×", 46)
        d.text(571, 240, "=", 46)
        note(d, "点补 1，保留平移" if w else "方向补 0，平移项消失")
    else:
        ruler(d, 112, 174, 293, 2, 10)
        d.arrow(112, 130, 112 + 586 * ramp(t, 0, 0.3), 130, "accent", 8)
        d.text(403, 67, "标尺   ·   毫米", 36)
        panel(d, 180, 323, "20 毫米", 227)
        d.arrow(315, 323, 460, 323, "muted")
        good = j == 6 and t > 0.16
        panel(d, 625, 323, "0.02 米" if good else "20 米", 265, "green" if good else "red")
        note(d, "20 米 ÷ 0.02 米 = 1000" if j == 6 else "正反都用错，往返误差仍为零")


def kinematics(d, j, t):
    if j < 2:
        wrist = j == 1 and t >= 0.47
        k = 0 if not j else (31 + 30 * ramp(t, 0.47, 0.79) if wrist else 30 * ramp(t, 0.02, 0.31))
        d.robot("piper", k, 0, 8, 472, 450)
        x, y = 626, 259
        d.text(x, 66, "转第六轴" if wrist else ("转第一轴" if j else "起始姿势"), 38, "ink", True)
        a = pi / 2 * ((k - 31) / 30 if wrist else k / 30)
        if wrist:
            arc(d, x, y, 105, 0, 2 * pi, "line", False)
            ax, ay = 95 * cos(a), 95 * sin(a)
            d.line(x - ax, y + ay, x + ax, y - ay, "muted", 8)
            d.dot(x + ax, y - ay, 13, "accent")
            d.dot(x, y, 12, "red")
        else:
            axes(d, 537, 336, 211)
            arc(d, 537, 336, 170, 0, pi / 2, "line", False)
            d.dot(537 + 170 * cos(a), 336 - 170 * sin(a), 13, "red")
        note(d, "PiPER 模型    ·    红点为夹爪基座原点")
    elif j in (2, 3):
        a = (200, 389)
        l = 173
        r = sqrt(2) if j == 2 else sqrt(2) + 0.86 * ramp(t, 0, 0.48)
        if j == 3 and 0.18 <= t <= 0.38:
            r = 2
        b = (200 + l * r / sqrt(2), 389 - l * r / sqrt(2))
        d.line(*a, 551, 38, "line", 4, True)
        arc(d, *a, l * 2, 0.1, pi / 2, "line", False)
        d.dot(*b, 23, "soft", "red", 5)
        h = sqrt(max(0, 1 - r * r / 4))
        for sign, c in ((1, "accent"), (-1, "green")):
            if sign < 0 and (r >= 2 or j == 2 and t < 0.55):
                continue
            joint = (
                a[0] + l * (min(1, r / 2) + sign * h) / sqrt(2),
                a[1] - l * (min(1, r / 2) - sign * h) / sqrt(2),
            )
            rod(d, a, joint, c)
            rod(d, joint, (a[0] + l * min(2, r) / sqrt(2), a[1] - l * min(2, r) / sqrt(2)), c)
        d.text(
            690,
            213,
            "两解" if r < 2 else ("一解" if r == 2 else "无解"),
            55,
            "red" if r > 2 else "accent",
            True,
        )
        d.text(685, 290, "每杆一格", 34, "muted")
        note(d, "理想平面双杆   ·   只约束末端位置")
    elif j == 5:
        axes(d, 149, 329, 147)
        d.arrow(149, 329, 284, 194, "orange", 7)
        d.arrow(580, 327, 716, 249, "accent", 5)
        d.arrow(580, 327, 502, 191, "green", 5)
        d.arrow(580, 327, 715, 192, "orange", 7)
        d.arrow(352, 268, 446, 268, "muted")
        note(d, "同一物理量，换一组坐标轴", 64)
        note(d, "功率 = 力 · 线速度 + 力矩 · 角速度" if t > 0.55 else "参考点对齐    ·    排列一致")
    elif j == 6:
        note(d, "中心差分  ·  角度扰动放大示意", 56)
        x, y = 407, 370
        d.line(x, y, x, 116, "muted", 3, True)
        for sign, c in ((1, "accent"), (-1, "green")):
            if sign < 0 and t < 0.25:
                continue
            rod(d, (x, y), (x - sign * 106, 144), c)
            d.text(x - sign * 195, 127, "+δ" if sign > 0 else "−δ", 42, c, True)
        if t > 0.48:
            d.arrow(505, 144, 319, 144, "orange", 6)
        note(d, "[ p(q + δ) − p(q − δ) ] ÷ (2δ)")
    else:
        col = min(5, int(t * 7)) if j == 4 else (5 if t < 0.52 else 0)
        for k in range(6):
            x = 256 + 86 * k
            hot = k == col
            d.text(x, 67, str(k + 1), 34, "accent" if hot else "muted", True)
            for r in range(6):
                y = 123 + r * 49
                d.rect(x - 40, y - 21, 80, 43, "soft" if hot else "alt")
                if hot and j == 7 and r < 3:
                    d.text(x, y, "369" if r == 1 and col == 0 else "0", 32, "accent", True)
                else:
                    d.dot(x, y, 7, ("green" if r >= 3 else "accent") if hot else "line")
        d.text(110, 172, "线速度", 36, "accent", True)
        d.text(110, 320, "角速度", 36, "green", True)
        d.line(47, 246, 764, 246, "line", 2)
        note(d, "每根轴对应一列   ·   示意" if j == 4 else "原点位置部分  ·  毫米 / 弧度，取整")


def clock(d, t, support=False):
    x = 112
    n = 5 if support else 8
    width = 620 / n
    d.line(x, 247, x + 620, 247, "line", 8)
    active = int(ramp(t, 0, 0.72) * n)
    for i in range(n + 1):
        px = x + i * width
        d.dot(px, 247, 13 if i in (0, n) else 8, "accent" if i <= active else "muted")
    for xx, label in [(x, "1.30" if support else "0.84"), (x + 620, "1.40" if support else "1.00")]:
        d.text(xx, 324, label + " 秒", 36, "ink", True)
    if active:
        d.arrow(x, 176, x + width * active, 176, "accent", 6)
    note(d, "控制周期   20 毫秒", 72)
    note(d, "左脚支撑    →    双脚支撑" if support else "旧样本    →    当前时刻")


def friction(d, j, t):
    note(d, "单点接触    ·    法向 100 牛", 48)
    d.poly([(407, 375), (267, 95), (547, 95)], "soft", "accent", 3)
    d.line(95, 376, 742, 376, "muted")
    d.arrow(407, 375, 407, 133, "ink", 5)
    if j == 4:
        d.text(616, 155, "静摩擦锥", 34, "accent")
        d.arrow(407, 375, 407 + 121 * ramp(t, 0.48, 0.77), 133, "green", 6)
        note(d, "静摩擦上限 = 100 × 0.5 = 50 牛")
    else:
        d.arrow(407, 375, 407 - 97 * ramp(t, 0.02, 0.35), 133, "orange", 7)
        d.arrow(407, 375, 310, 375, "orange", 6)
        d.text(199, 303, "40 牛", 37, "orange", True)
        if j == 7 and t > 0.08:
            d.arrow(425, 342, 650, 342, "red", 6)
            d.text(647, 285, "正在滑动", 36, "red", True)
        else:
            d.text(648, 275, "滑动？", 38, "muted", True)
        note(d, "动摩擦力 = 100 × 0.4 = 40 牛" if j == 7 else "四十牛在锥内，脚就没滑吗？")
    d.dot(407, 375, 11, "ink")


def dynamics(d, j, t):
    if j == 0:
        d.rect(140, 221, 95, 177, "alt", "line")
        rod(d, (188, 218), (431, 218))
        rod(d, (431, 218), (655, 218), "green")
        d.rect(606, 139, 98, 66, "soft", "muted")
        d.arrow(655, 219, 655, 373, "red", 7)
        d.text(728, 309, "重力", 34, "red")
        arc(d, 188, 218, 80, 0, pi * ramp(t, 0.15, 0.54), "orange")
        note(d, "静止   ·   用电机力矩平衡重力矩")
    elif j == 1:
        d.robot("hero", 6, 0, 0, 474, 444)
        axes(d, 588, 274, 148)
        d.arrow(588, 274, 493, 355, "violet")
        arc(d, 588, 274, 84, -1.2, -1.2 + 1.9 * ramp(t, 0.3, 0.7), "orange")
        note(d, "基座 6 项   +   关节 29 项")
    elif j in (2, 3):
        note(d, "接触点的速度映射" if j == 2 else "全身动力学   ·   按行分块", 55)
        for i, (x, s) in enumerate(
            zip(
                (210, 465, 686),
                ("全身速度", "接触雅可比", "点速度")
                if j == 2
                else ("惯性与偏置", "电机项", "接触项"),
            )
        ):
            d.text(x, 129, s, 35, "ink", True)
            for k in range(2):
                if j == 2:
                    continue
                content = (("基座", "关节"), ("0", "τ"), ("基座", "关节"))[i][k]
                panel(
                    d,
                    x,
                    211 + k * 105,
                    content,
                    170,
                    "muted"
                    if i == 1 and k == 0
                    else ("accent" if k == 0 else "green")
                    if t >= i / 3
                    else "muted",
                )
        if j == 2:
            d.arrow(118, 190, 772, 190, "accent", 6)
            if t > 0.24:
                d.arrow(772, 284, 118, 284, "green", 6)
                for x, s in zip((181, 452, 702), ("广义力", "雅可比转置", "接触力")):
                    d.text(x, 352, s, 35, "green", True)
            note(d, "35 项" if t < 0.24 else "力沿反方向映射回全身")
        else:
            for x, s in ((339, "="), (575, "+")):
                d.text(x, 269, s, 45, "muted", True)
            note(d, "上方六行没有直接电机输入" if t > 0.5 else "基座 6 行    ·    驱动 29 行")
    elif j == 5:
        clock(d, t)
    else:
        friction(d, j, t)


@lru_cache(None)
def response(limit):
    q, v, h = 0.1, 0, 0.01
    points = []
    for k in range(201):
        u = min(limit, max(-limit, -100 * q - 10 * v))
        points.append((k, q, u))
        q, v = q + h * v + h * h * u / 2, v + h * u
    return points


def control(d, j, t):
    if j == 0:
        d.line(421, 359, 421, 104, "line", 4, True)
        a = 0.65 * (1 - ramp(t, 0.16, 0.85))
        rod(d, (421, 359), (421 + 233 * sin(a), 359 - 233 * cos(a)))
        arc(d, 421, 359, 142, 0.92, pi / 2, "orange")
        d.text(300, 129, "零位", 37, "green", True)
        note(d, "回零方向   ·   偏角放大示意")
    elif j == 1:
        note(d, "第一拍    ·    力矩 / 牛米", 63)
        for i, (s, c, v) in enumerate([("请求", "orange", 10), ("执行", "accent", 4)]):
            y = 190 + 113 * i
            d.text(105, y, s, 36, c, True)
            d.rect(189, y - 25, 537, 50, "alt")
            scale = ramp(t, 0, 0.25) if i == 0 else ramp(t, 0.26, 0.52)
            d.rect(726 - v * 52 * scale, y - 25, v * 52 * scale, 50, c)
            d.text(778, y, "−" + str(v), 35, c, True)
        d.line(518, 132, 518, 377, "red", 4, True)
        note(d, "10 毫秒后   ·   −0.04 弧度 / 秒" if t > 0.55 else "负向限制   −4 牛米")
    elif j == 2:
        zoom = t > 0.30
        f = lambda k, q: (
            (99 + 670 * k / 200, 249 - 5220 * q) if zoom else (99 + 670 * k / 200, 344 - 2280 * q)
        )
        d.line(99, 87, 99, 389, "muted", 2)
        d.line(99, f(0, 0)[1], 769, f(0, 0)[1], "muted", 3)
        if not zoom:
            d.rect(99, 91, 33.5, 253, "soft")
        for limit, c in [(100, "muted"), (4, "accent")]:
            points = [f(k, q) for k, q, u in response(limit) if not zoom or 92 <= f(k, q)[1] <= 390]
            d.poly(points, None, c, 5)
            if zoom:
                k = 80 if limit == 100 else 84
                d.line(*f(k, 0), f(k, 0)[0], 397, c, 3, True)
                d.dot(*f(k, response(limit)[k][1]), 7, c)
                if t > 0.62:
                    d.text(
                        481 if limit == 100 else 679,
                        160,
                        "0.80 秒" if limit == 100 else "0.84 秒",
                        32,
                        c,
                        True,
                    )
        for k in (0, 1, 2):
            d.text(99 + 335 * k, 424, str(k) + " s", 31, "muted")
        d.text(222, 54, "不限幅", 35, "muted", True)
        d.text(595, 54, "限幅 ±4 牛米", 35, "accent", True)
        note(d, "放大零位附近的超调" if zoom else "角度响应    ·    左侧为限幅区", 478)
    elif j == 3:
        note(d, "限速下寻找误差最小的解", 58)
        d.rect(189, 105, 308, 264, "soft")
        d.line(75, 369, 791, 369, "muted")
        d.poly([(x, 332 - 0.001 * (x - 610) ** 2) for x in range(158, 783, 4)], None, "accent", 5)
        d.line(497, 96, 497, 372, "red", 4, True)
        x = 610 - 113 * ramp(t, 0.45, 0.88)
        d.dot(x, 332 - 0.001 * (x - 610) ** 2, 13, "green")
        d.text(327, 176, "允许范围", 36, "accent")
        d.text(620, 207, "速度上限", 34, "red")
        note(d, "横轴为关节速度    ·    纵轴为误差平方")
    elif j == 4:
        note(d, "靠近限位时的两种预测", 54)
        d.line(86, 128, 775, 128, "red", 4, True)
        d.text(155, 91, "关节限位", 33, "red")
        d.line(86, 365, 248, 310, "ink", 7)
        for k in range(5):
            d.line(248 + 91 * k, 310 - 49 * k, 339 + 91 * k, 261 - 49 * k, "orange", 4, True)
        d.poly(
            [
                (248 + i * 10, 310 - 155 * (1 - (1 - i / 46) ** 2))
                for i in range(1 + int(46 * ramp(t, 0.18, 0.75)))
            ],
            None,
            "green",
            6,
        )
        d.dot(248, 310, 10)
        note(d, "过去  ←     现在     →  未来")
    elif j == 5:
        dx = 120 * ramp(t, 0.04, 0.45)
        d.rect(669, 95, 53, 293, "muted")
        d.rect(91 + dx, 192, 109, 111, "soft", "accent", 5)
        pts = [
            (200 + dx + (469 - dx) * i / 16, 247 + (0 if i in (0, 16) else 43 * (-1) ** i))
            for i in range(17)
        ]
        d.poly(pts, None, "accent", 6)
        d.arrow(551, 127, 551 - dx, 127, "orange", 6)
        note(d, "运动偏差 → 力" if t < 0.5 else "测到外力 → 调整运动参考")
    else:
        note(d, "延迟一拍的速度反馈", 61)
        d.line(420, 121, 420, 375, "line", 3, True)
        for i, x in enumerate([219, 620]):
            d.text(x, 163, "上一拍" if not i else "当前", 35, "muted")
            d.dot(x, 253, 11, "ink")
            d.arrow(x, 253, x + 145 * (-1) ** i, 253, "accent", 7)
            if i == 0 or t > 0.55:
                d.arrow(x, 335, x - 145, 335, "orange", 7)
        note(
            d,
            "蓝色速度 × 橙色阻尼力矩    →    正功率"
            if t > 0.5
            else "速度已经反向，阻尼仍在用旧读数",
        )


def summary_model(d, j, t):
    if j in (5, 6):
        clock(d, t, True)
    elif j in (0, 4):
        d.robot("hero" if j == 4 else "feet", 13 + 31 * t, 0, 5, 504, 429)
        if j == 4:
            d.text(634, 145, "35", 61, "accent", True)
            d.arrow(634, 200, 634, 279, "muted")
            d.text(634, 335, "29", 61, "green", True)
            note(d, "全身速度分量    →    关节力矩个数")
        else:
            d.dot(627, 157, 21, "accent")
            d.line(627, 170, 555, 352, "ink", 8)
            d.line(520, 355, 753, 355, "muted")
            d.dot(555, 351, 11, "green")
            note(d, "接触几何    →    质点示意")
    elif j == 1:
        axes(d, 233, 361, 283)
        d.rect(276, 226, 104, 102, "soft", "green", 4)
        d.dot(321, 269, 10, "green")
        d.line(321, 269, 482, 170, "muted", 3, True)
        d.dot(482, 170, 16, "accent")
        d.arrow(482, 170, 482 + 186 * ramp(t, 0.24, 0.6), 170, "accent", 6)
        d.arrow(482, 170, 482, 170 - 90 * ramp(t, 0.35, 0.72), "green", 6)
        d.text(656, 327, "水平俯视", 34, "muted")
        note(d, "前后、左右各有位置和速度")
    elif j == 2:
        angular(d, t)
    elif j == 3:
        note(d, "右脚悬空时，地面力为零", 65)
        for i in range(7):
            x = 125 + i * 96
            d.dot(x, 337, 10, "green")
            d.dot(x, 337 - 146 * sin(i * pi / 6), 10, "accent")
            if i in (0, 6):
                d.arrow(x, 323, x, 190, "orange", 5)
        x = 125 + 576 * t
        d.line(x, 127, x, 375, "muted", 3, True)
        note(d, "预测未来受力    →    用新观测重算")


def angular(d, t):
    for i, (label, c) in enumerate([("线动量", "accent"), ("角动量", "orange")]):
        x = 221 + i * 399
        d.text(x, 83, label, 39, c, True)
        d.dot(x, 252, 23, "ink")
        if i:
            arc(d, x, 252, 104, 0.12, pi * (0.25 + 1.48 * ramp(t, 0.30, 0.82)), c)
        else:
            d.arrow(x + 20, 249, x + 160, 201, c, 7)
        for k in range(3):
            d.dot(x - 47 + 47 * k, 396, 10, c)
    note(d, "按同一组坐标轴合计六个分量", 470)


def force_arm(d, x, labels):
    d.line(85, 386, 762, 386, "muted", 3)
    d.line(339, 102, 339, 378, "muted", 3, True)
    d.arrow(x, 382, x, 98, "green", 7)
    d.dot(339, 199, 20, "accent")
    d.text(230, 195, "质心", 34, "accent", True)
    d.text(x + 89, 94, "100 牛" if labels else "外力", 32, "green", True)
    if x > 458:
        d.line(339, 274, x, 274, "orange", 5)
        d.text(
            (339 + x) / 2, 322, "5 厘米" if labels else "力臂", 33, "orange", True, limit=x - 342
        )


def momentum(d, j, t):
    if j in (0, 2):
        note(d, "腾空示意    ·    忽略空气阻力", 53)
        q = ramp(t, 0.19, 0.83)
        # 侧视图，将双臂合为一条杆。各部分相反转动，仅示意方向。
        x, y = 408, 268
        tilt = -0.34 * q
        shoulder = x - 103 * sin(tilt), y - 103 * cos(tilt)
        d.line(x + 93 * sin(tilt), y + 93 * cos(tilt), *shoulder, "ink", 28)
        d.dot(x - 145 * sin(tilt), y - 145 * cos(tilt), 27, "ink")
        sweep = 0.17 + 1.14 * q
        hand = shoulder[0] + 167 * sin(sweep), shoulder[1] + 167 * cos(sweep)
        rod(d, shoulder, hand)
        d.dot(x, y, 13, "green")
        arc(d, x, y, 163, pi * 0.90, pi * 0.90 - 0.71 * q, "orange")
        arc(d, *shoulder, 205, -1.09, -1.09 + 0.79 * q, "accent")
        d.text(155, 182, "躯干", 36, "orange", True)
        d.text(735, 253, "手臂", 36, "accent", True)
        if j == 2:
            d.arrow(x, 267, x, 407, "green", 6)
        note(d, "总角动量保持不变" if j == 2 else "内部转动可以彼此抵消")
    elif j == 1:
        angular(d, t)
    elif j in (3, 6, 7):
        x = 339 + 225 * (ramp(t, 0.20, 0.58) if j != 3 else ramp(t, 0.12, 0.40))
        force_arm(d, x, j != 3)
        note(
            d,
            {
                3: "作用线偏离质心，产生力矩",
                6: "相同的力，作用线平移",
                7: "力矩大小   0  →  5 牛米",
            }[j],
        )
    elif j == 4:
        for i in range(6):
            for k in range(35):
                d.rect(63 + 15 * k, 120 + 39 * i, 11, 32, "accent" if k < 35 * t else "line")
            d.dot(727, 134 + 39 * i, 10, "green" if i < 3 else "orange")
        d.arrow(612, 233, 687, 233, "muted", 5)
        note(d, "输入 35 项   ·   输出 6 项", 58)
        note(d, "质心动量矩阵    ·    维数示意")
    else:
        note(d, "TALOS  全身跟踪   ·   论文数据", 55)
        arc(d, 215, 252, 118, 0, 2 * pi, "line", False)
        d.dot(215 + 118 * cos(2 * pi * t), 252 - 118 * sin(2 * pi * t), 16, "accent")
        d.text(215, 255, "圆轨迹", 35, "muted")
        d.rect(425, 192, 332, 52, "alt")
        d.rect(425, 192, 332 * 0.91 * ramp(t, 0.27, 0.6), 52, "accent")
        d.line(757, 125, 757, 307, "red", 4, True)
        d.text(711, 105, "10 ms", 33, "red")
        d.text(576, 298, "平均 9.1 ms", 36, "accent", True)
        note(d, "一次迭代    ·    偶有超时")


def plan(d, j, t):
    if j == 1:
        path(d, ["动力学", "可行计划", "代价"], t)
        note(d, "足离地  →  该脚接触力为零")
    elif j == 2:
        note(d, "速度改变量的平方和", 58)
        for k, (v, c) in enumerate([(100, "muted"), (50, "accent")]):
            x = 107 + k * 387
            for i, a in enumerate([v, 100 - v]):
                h = 2.04 * a * ramp(t, 0, 0.35)
                d.rect(x + i * 118, 341 - h, 98, h, c)
                d.text(x + i * 118 + 49, 307 - h, str(a), 35, c, True)
            d.line(x - 30, 343, x + 242, 343, "ink", 3)
            d.text(x + 109, 411, "10 000" if not k else "5 000", 45, c, True)
    elif j == 5:
        note(d, "计划还有效吗？", 65)
        d.line(100, 238, 761, 238, "line", 9)
        d.line(522, 130, 522, 338, "red", 4, True)
        d.text(522, 104, "截止时刻", 33, "red")
        d.arrow(100, 238, 100 + 627 * ramp(t, 0, 0.52), 238, "orange", 7)
        d.text(643, 310, "旧解过期", 35, "orange", True)
        note(d, "拒绝过期动作  →  备用控制器" if t > 0.45 else "计算迟到")
    else:
        vx = [100, 50, 0]
        x = lambda k: 142 + k * 195
        y = lambda a: 375 - 2.63 * a
        d.line(95, 375, 800, 375, "muted", 3)
        for i in range(4):
            d.text(x(i), 415, f"第 {i} 拍", 31, "muted")
        for k in range(2):
            d.line(x(k), y(vx[k]), x(k + 1), y(vx[k + 1]), "muted", 4, True)
        d.dot(x(0), y(100), 11)
        d.text(76, y(100), "100", 34, "accent", True)
        d.text(x(1) - 49, y(50) + 35, "50", 34, "muted")
        if j != 0 or t > 0.7:
            d.line(x(0), y(100), x(1), y(50), "accent", 7)
            d.dot(x(1), y(50), 10)
        if j >= 3 and (j != 3 or t > 0.35):
            d.arrow(x(1), y(50), x(1), y(90), "orange", 6)
            d.dot(x(1), y(90), 11, "orange")
            d.text(x(1) - 18, y(90) - 40, "90", 36, "orange", True)
            if j == 7:
                for k in range(2):
                    d.line(x(k + 1), y(90 - 45 * k), x(k + 2), y(45 - 45 * k), "green", 5, True)
                d.text(x(2), y(45) - 39, "45", 35, "green", True)
            elif j == 6:
                d.text(x(2), y(45), "？", 62, "green", True)
            elif j == 4 and t > 0.4:
                d.rect(x(1) - 12, 116, 420, 241, None, "green", 3)
                d.text(x(2) + 61, 176, "新窗口", 36, "green", True)
        note(d, "速度  /  毫米每秒", 46)
        note(d, "实线已执行    ·    虚线是计划", 474)


def whole_body(d, j, t):
    if j in (0, 3, 6, 7):
        cup = 440 + 280 * ramp(t, 0, 0.78) if j == 0 else 720
        reach = min(cup, 510)
        d.line(78, 306, 790, 306, "muted", 4)
        d.rect(cup - 30, 209, 60, 94, "soft", "orange", 5)
        d.dot(cup + 47, 251, 17, None, "orange", 5)
        d.line(160, 169, 160, 303, "muted", 23)
        joint = (160 + (reach - 160) / 2, 221 - sqrt(max(0, 175**2 - ((reach - 160) / 2) ** 2)))
        rod(d, (160, 221), joint)
        rod(d, joint, (reach, 221), "green")
        d.line(510, 124, 510, 309, "red", 3, True)
        if j:
            ruler(d, 160, 327, 70, 8, 1)
            note(d, "手掌前移距离  /  厘米", 52)
        else:
            note(d, "平面伸手示意   ·   目标越移越远", 52)
        if j and t > 0.28:
            d.arrow(514, 155, 720, 155, "orange", 5)
            d.text(616, 119, "差 3 厘米", 32, "orange", True)
        if j == 6:
            note(d, "允许误差" if t < 0.36 else "必须前移至少八厘米")
        elif j == 7:
            note(d, "区间无交集    →    请求回退")
        else:
            note(d, "手掌到达上限" if reach < cup else "杯子仍在可达范围")
    elif j == 1:
        for k, (y, c) in enumerate([(159, "green"), (365, "red")]):
            d.line(122, y, 735, y, "muted", 3)
            x = 280 + 225 * t * k
            d.rect(x - 86, y - 53, 172, 52, "soft", c, 4)
            d.dot(x, y, 9, c)
            if k:
                d.arrow(x + 90, y - 25, x + 197, y - 25, c, 5)
        note(d, "初速为零   ·   停留原地", 51)
        note(d, "初速非零   ·   仍在滑动")
    elif j == 2:
        friction(d, 4, t)
    elif j == 4:
        note(d, "任务空间逆动力学", 69)
        panel(d, 198, 184, "加速度", 219)
        panel(d, 198, 321, "接触力", 219, "green")
        d.arrow(324, 183, 490, 238, "accent" if t > 0.3 else "muted")
        d.arrow(324, 321, 490, 266, "green")
        panel(d, 635, 252, "驱动行", 235, "orange" if t < 0.66 else "accent")
        note(d, "已知加速度和接触力，恢复关节力矩")
    else:
        path(d, ["任务误差", "约束残差", "求解状态"], t)
        note(d, "已知不可行  ≠  计算超时")


def draw(d, n, j, t):
    {
        4: geometry,
        5: kinematics,
        6: dynamics,
        7: control,
        8: summary_model,
        10: momentum,
        11: plan,
        12: whole_body,
    }[n](d, j, t)
