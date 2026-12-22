"""从桌面坐标到全身控制的动态示意。d 的坐标为 840 × 510。"""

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


def block(d, x, y, r=23):
    d.rect(x - r, y - r, 2 * r, 2 * r, "red")
    d.dot(x, y, 4, "bg")


def grip(d, x, y, c="accent"):
    d.poly([(x - 27, y - 15), (x - 27, y + 25), (x + 27, y + 25), (x + 27, y - 15)], None, c, 8)
    d.line(x, y + 25, x, y + 47, c, 12)
    d.dot(x, y, 7, c)


def geometry(d, j, t):
    if j == 5:
        x = 177 + 302 * ramp(t, 0.33, 0.65)
        a = 0.5 * pi * ramp(t, 0.0, 0.31)
        for i in range(4):
            d.line(177 + i * 151, 118, 177 + i * 151, 329, "line", 3)
        d.line(177, 176, 630, 176, "line", 3)
        ruler(d, 177, 327, 151, 3, 1)
        d.line(177, 327, 328, 327, "line", 10)
        arc(d, 177, 327, 151, 0, pi / 2, "muted", False)
        d.arrow(x, 327, x + 151 * cos(a), 327 - 151 * sin(a), "accent", 9)
        d.dot(x, 327, 11, "ink")
        if t > 0.33:
            d.arrow(177, 111, x, 111, "orange", 5)
        note(d, "逆时针转 90°" if t < 0.33 else "起点向右平移两格", 55)
        note(d, "尺长始终是一格" if t < 0.66 else "尺尖位置    右 2 格，上 1 格")
        return
    if j == 6:
        a = pi / 2 * ramp(t, 0, 0.29) - pi / 4 * ramp(t, 0.52, 0.8)
        x, y, r = 254, 224, 151
        d.dot(x, y, r, None, "line", 4)
        for k, c in enumerate(["accent", "green"]):
            b = a + pi / 2 * k
            d.arrow(x, y, x + r * cos(b), y - r * sin(b), c, 7)
        d.dot(x, y, 9, "ink")
        if t < 0.5:
            for k, c in enumerate(["accent", "green"]):
                b = a + pi / 2 * k
                panel(d, 548 + 143 * k, 119, ["原右轴", "原上轴"][k], 130, c)
                for i, v in enumerate([cos(b), sin(b)]):
                    d.text(548 + 143 * k, 223 + 83 * i, f"{v + 0.00001:.2f}", 37, c, True)
            note(d, "每列记录一根轴转动后的方向")
        else:
            d.line(x + r, y, x, y - r, "muted", 3, True)
            d.dot(x + r / 2, y - r / 2, 9, "orange")
            d.line(x, y, x + r / 2, y - r / 2, "orange", 5)
            d.text(638, 176, "圆弧中点", 38, "accent", True)
            d.text(638, 259, "直线中点", 38, "orange", True)
            note(d, "转过 45°    ·    沿圆弧走，长度不变")
        return
    for k in range(9):
        d.line(136 + k * 70, 40, 136 + k * 70, 390, "line", 2)
    for k in range(6):
        d.line(136, 40 + 70 * k, 696, 40 + 70 * k, "line", 2)
    d.rect(136, 40, 560, 350, None, "muted", 3)
    if j or t > 0.35:
        d.arrow(136, 390, 740, 390, "accent", 5)
        d.arrow(136, 390, 136, 19, "green", 5)
        d.text(784, 390, "右", 36, "accent", True)
        d.text(81, 44, "上", 36, "green", True)
    d.dot(136, 390, 11, "ink")
    block(d, 556, 110)
    if j < 2:
        if j:
            d.arrow(136, 390, 136 + 420 * ramp(t, 0.01, 0.29), 390, "orange", 7)
            if t > 0.3:
                d.arrow(556, 390, 556, 390 - 256 * ramp(t, 0.3, 0.62), "orange", 7)
            d.text(334, 351, "6 格", 35, "orange", True)
            if t > 0.38:
                d.text(632, 256, "4 格", 35, "orange", True)
        note(d, "桌角为起点    ·    每格 5 厘米" if not j or t < 0.6 else "右 30 厘米，上 20 厘米")
        return
    x = 276 if j == 2 else (276 + 70 * ramp(t, 0.25, 0.62) if j == 3 else 346)
    if j in (2, 8):
        d.line(x, 250, x, 390, "muted", 3, True)
        if j == 2:
            d.line(136, 250, x, 250, "muted", 3, True)
        d.arrow(x + 32, 250, 556, 250, "accent", 6)
        if t > 0.33:
            d.arrow(556, 250, 556, 135, "green", 6)
        d.text((x + 556) / 2, 298, "4 格" if j == 2 else "15 厘米", 35, "accent", True)
        if t > 0.33:
            d.text(651, 176, "2 格" if j == 2 else "10 厘米", 35, "green", True)
        note(d, "从夹爪中心量到红方块中心" if j == 2 else "剩下的距离    →    交给肩和肘")
    elif j == 3:
        if t > 0.35:
            grip(d, 276, 250, "line")
        d.arrow(x, 250, x, 141, "green", 7)
        note(d, "向右移动一格    ·    箭头仍然朝上")
    elif j == 4:
        d.arrow(x, 250, 556, 110, "accent", 6)
        if t > 0.53:
            f = ramp(t, 0.53, 0.87)
            d.arrow(x - 180 * f, 250 + 97 * f, 556 - 180 * f, 110 + 97 * f, "green", 6)
        note(d, "同一向量    ·    向右三格，向上两格")
    elif j == 7:
        d.line(556, 137, 556, 322, "muted", 3, True)
        d.line(346, 324, 486, 324, "green", 10)
        d.text(416, 366, "允许范围", 32, "green", True)
        x += 140 * ramp(t, 0.27, 0.73)
        d.arrow(x, 186, 556, 186, "orange", 5)
        note(d, "电脑试算    ·    最多右移两格" if t < 0.7 else "走满两格后，横向仍差一格")
    grip(d, x, 250)


def kinematics(d, j, t):
    if j < 2:
        wrist = j == 1 and t >= 0.62
        k = (
            12 * ramp(t, 0.24, 0.8)
            if not j
            else (31 + 30 * ramp(t, 0.62, 0.94) if wrist else 30 * ramp(t, 0.25, 0.57))
        )
        d.robot("piper", k, 0, 8, 472, 450)
        x, y = 626, 259
        d.text(
            x, 66, "转第六轴" if wrist else ("转第一轴" if j else "底座带动手臂"), 38, "ink", True
        )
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
        note(d, "PiPER 模型    ·    红点在夹爪底部")

    elif j == 2:
        a = 0.56 * ramp(t, 0.11, 0.46)
        b = a + 1.49 * ramp(t, 0.48, 0.78)
        e = (135 + 256 * cos(a), 361 - 256 * sin(a))
        p = (e[0] + 187 * cos(b), e[1] - 187 * sin(b))
        arc(d, 135, 361, 256, 0, 0.56, "line", False)
        if t >= 0.46:
            arc(d, *e, 187, 0.56, 0.56 + 1.49, "line", False)
        rod(d, (135, 361), e)
        rod(d, e, p, "green")
        d.text(79, 358, "肩", 36, "accent", True)
        d.text(e[0] + 29, e[1] + 47, "肘", 36, "green", True)
        d.text(p[0] + 58, p[1], "手", 36, "ink", True)
        note(d, "先转肩    →    肘的位置改变    →    再弯肘")
    elif j in (3, 4):
        for x in [167, 323, 479, 635]:
            d.line(x, 151, x, 307, "line", 3)
        for y in [151, 307]:
            d.line(167, y, 635, y, "line", 3)
        ruler(d, 167, 338, 156, 3, 1)
        a = (167, 307)
        b = (323, 151)
        far = j == 4 and t >= 0.65
        if j == 4 and t > 0.31 and not far:
            d.poly([a, (323, 307), b], None, "line", 11)
            e = (167, 151)
        else:
            e = (323, 307)
        block(d, 635 if far else 323, 307 if far else 151, 26)
        rod(d, a, e)
        rod(d, e, (479, 307) if far else b, "green")
        if far:
            d.arrow(500, 307, 601, 307, "orange", 5)
        note(d, "每段一格    ·    从肩膀量起", 62)
        note(
            d,
            ("已知角度，求位置" if t < 0.33 else "已知位置，求角度")
            if j == 3
            else ("伸直仍差一格" if far else "手的位置相同，肘的位置不同"),
        )
    elif j in (5, 6):
        s, e, p = (170, 373), (434, 373), (434, 205)
        rod(d, s, e)
        rod(d, e, p, "green")
        d.text(125, 374, "肩", 36, "accent", True)
        d.text(488, 374, "肘", 36, "green", True)
        # 两个单位角速度下的瞬时切线，方向与肩到手、肘到手的连线垂直。
        a = 0.40
        q = (p[0] - 168 * a, p[1] - 264 * a)
        v = 168 * a * (1 + ramp(t, 0.32, 0.6) if j == 6 else 1)
        if j == 5:
            if t < 0.33:
                arc(d, *s, sqrt(264**2 + 168**2), 0.5667, 1.05, "line", False)
            elif t < 0.66:
                arc(d, *e, 168, pi / 2, pi / 2 + 0.72, "line", False)
        if j == 6 or t < 0.33 or t > 0.65:
            d.arrow(*p, *q, "accent", 6)
        if t >= 0.33 or j == 6:
            h = q if t > 0.65 else p
            d.arrow(*h, h[0] - v, h[1], "green", 6)
        if t > 0.65:
            d.arrow(*p, q[0] - v, q[1], "orange", 6)
        for k, (s, c) in enumerate(
            [("肩的贡献", "accent"), ("肘的贡献", "green"), ("合成速度", "orange")]
        ):
            if t >= k / 3 or (k == 1 and j == 6):
                d.text(643, 103 + 96 * k, s, 37, c, True)
        note(d, "同一姿势下，把两支箭头首尾相接" if j == 5 else "肘转得快一倍，绿色箭头长一倍")
    elif j == 7:
        rod(d, (129, 260), (367, 260))
        rod(d, (367, 260), (605, 260), "green")
        if t > 0.22:
            d.arrow(605, 260, 605, 67, "accent", 8)
            d.arrow(605, 260, 605, 357, "green", 8)
        if t > 0.55:
            d.line(627, 260, 747, 260, "red", 4, True)
            d.text(694, 220, "缺失", 34, "red", True)
        note(d, "同一时刻，手只能沿竖直方向起步")
    else:
        d.robot("piper", 62 + 10 * ramp(t, 0.45, 0.84), 0, 0, 459, 448)
        d.line(483, 345, 783, 345, "muted", 6)
        block(d, 632, 317 - 77 * ramp(t, 0.57, 0.85), 28)
        y = 317 - 77 * ramp(t, 0.57, 0.85)
        dx = 50 - 17 * ramp(t, 0.32, 0.54)
        d.poly(
            [(632 - dx, y + 13), (632 - dx, y - 48), (632 + dx, y - 48), (632 + dx, y + 13)],
            None,
            "accent",
            8,
        )
        d.line(632, y - 48, 632, y - 97, "accent", 12)
        note(d, "机械臂模型    ·    重新核对距离与桌沿")


def shoe(d, x, y, c="accent"):
    d.line(94, y, 751, y, "muted", 4)
    for px in range(105, 760, 157):
        d.line(px, y, px - 51, y + 44, "line", 5)
    d.line(419, y - 69, 419, y + 48, "muted", 3, True)
    d.poly(
        [
            (x - 72, y - 94),
            (x - 4, y - 94),
            (x + 7, y - 53),
            (x + 86, y - 34),
            (x + 88, y),
            (x - 72, y),
        ],
        "soft",
        c,
        5,
    )
    d.dot(x, y, 9, c)


def dynamics(d, j, t):
    if j < 4:
        lift = 99 * ramp(t, 0.25, 0.67) if j == 2 else 0
        x = (436 + 202 * ramp(t, 0.24, 0.62)) if j == 1 else 638
        y = 268 - lift
        e = (355 + lift * 0.07, 268 - lift * 0.24)
        rod(d, (105, 268), e)
        rod(d, e, (638, y), "green")
        d.text(103, 318, "肩", 37, "accent", True)
        d.text(326, e[1] + 48, "肘", 37, "green", True)
        if j != 3:
            d.rect(x - 73, y - 65, 146, 51, "soft", "violet", 6)
            d.line(x - 66, y - 40, x + 46, y - 40, "violet", 4)
            d.text(x, y - 106, "同一本书" if j else "书", 35, "violet", True)
        else:
            block(d, x, y - 47, 32)
        d.arrow(x, y - 11, x, y + 86, "red", 7)
        if j == 0:
            if t > 0.4:
                arc(d, 355, 268, 79, 1.3, -0.58, "red")
            if t > 0.65:
                arc(d, 355, 268, 137, -0.36, 1.3, "orange")
            note(d, "书向下压" if t < 0.65 else "电机提供反方向的力矩")
        elif j == 1:
            d.line(355, 356, x, 356, "orange", 6)
            d.dot(355, 356, 8, "orange")
            note(d, "离肘部越远，书的力矩越大")
        elif j == 2:
            d.arrow(554, y, 554, y - 67 - lift * 0.4, "orange", 6)
            if t > 0.51:
                arc(d, 105, 268, 85, 0.2, 1.3, "accent")
            if t > 0.63:
                arc(d, *e, 90, 0.39, 1.5, "green")
            note(d, "先托住，再加速抬起")
        else:
            if t > 0.23:
                d.line(355, 359, x - 10, 359, "green", 7)
            if t > 0.47:
                d.line(105, 392, x - 10, 392, "accent", 7)
            note(d, "同一股向下的力，对肩膀的力矩更大")
    elif j == 4:
        d.robot("hero", 84, 52, 7, 367, 367)
        d.rect(91, 367, 277, 33, "soft", "muted", 4)
        if t > 0.22:
            block(d, 297, 168)
        d.arrow(214, 426, 214, 297, "green", 7)
        for k, label in enumerate(["空手", "托住方块"]):
            x = 473 + 194 * k
            h = 171 + 72 * k * ramp(t, 0.28, 0.69)
            d.rect(x - 46, 338 - h, 92, h, "accent" if not k else "green")
            d.text(x, 384, label, 34, "ink", True)
        d.line(402, 338, 764, 338, "muted", 3)
        d.line(401, 167, 768, 167, "muted", 3, True)
        note(d, "重新站稳后，秤的读数增大    ·    示意")
    elif j == 5:
        d.robot("hero", 76, 7, 7, 422, 422)
        for i, (dx, dy, c) in enumerate(
            [(142, 0, "accent"), (-91, 97, "orange"), (0, -140, "green")]
        ):
            d.arrow(601, 224, 601 + dx, 224 + dy, c, 6)
            if t > 0.36:
                arc(d, 601 + dx * 0.64, 224 + dy * 0.64, 36, 0.3, 4.9, c)
        d.dot(601, 224, 10, "ink")
        if t > 0.68:
            d.arrow(218, 423, 218, 318, "green", 7)
        note(d, "整个身体    ·    三个方向移动，三种转动")
    elif j == 7:
        x = 273 + 270 * ramp(t, 0.04, 0.77)
        shoe(d, 419, 363, "green")
        rod(d, (x, 124), ((x + 419) * 0.5 + 91, 201))
        rod(d, ((x + 419) * 0.5 + 91, 201), (419, 285), "green")
        d.arrow(x, 76, x + 128, 76, "accent", 6)
        d.text(x - 70, 76, "身体", 34, "accent", True)
        d.arrow(406, 225, 260, 225, "orange", 5)
        note(d, "脚踩稳时    ·    相对身体，脚在后退")
    else:
        x = 419 - (147 * ramp(t, 0.32, 0.78) if j == 6 else 126 * ramp(t, 0.16, 0.52))
        shoe(d, x, 329)
        d.text(419, 399, "地砖接缝", 34, "muted", True)
        if j == 6:
            d.arrow(x, 317, x, 108, "green", 7)
            d.arrow(x + 10, 318, x + 176, 318, "orange", 7)
            d.text(x + 212, 239, "摩擦力向前", 33, "orange", True)
            d.text(x - 96, 99, "支撑力", 35, "green", True)
            note(d, "摩擦不足时，鞋底可能向后滑")
        else:
            d.line(419, 116, 419, 249, "line", 4, True)
            d.line(x, 116, x, 227, "line", 4, True)
            if t > 0.25:
                d.arrow(419, 151, x, 151, "orange", 6)
            note(d, "始终贴地" if t < 0.52 else "沿地面滑了 2 厘米", 72)
            note(d, "贴住地面也可能在滑动")


def spring(d, x, y, w, c="accent"):
    d.poly(
        [(x, y)] + [(x + k * w / 16, y + (-1) ** k * 19) for k in range(1, 16)] + [(x + w, y)],
        None,
        c,
        6,
    )


def control(d, j, t):
    if j in (0, 7, 8):
        x = (
            5 * min(1, 2 * t) + 8
            if j == 0
            else 13 + 2 * ramp(t, 0.23, 0.53)
            if j == 7
            else 15 + 2 * ramp(t, 0, 0.37)
        )
        px = 120 + 60 * (x - 8)
        d.line(540, 93, 540, 342, "red", 3, True)
        block(d, 540, 120)
        grip(d, px, 249)
        if j == 7 and t > 0.28:
            grip(d, 420, 249, "muted")
        if j == 7 and t > 0.63:
            d.arrow(540, 195, 660, 195, "orange", 6)
        if j == 8:
            d.arrow(540, 196, px, 196, "orange", 6)
        if j == 0 and t > 0.52:
            d.arrow(px, 196, 540, 196, "orange", 6)
        d.line(120, 335, 720, 335, "muted", 3)
        for i in range(11):
            d.text(120 + 60 * i, 374, str(i + 8), 32, "ink")
            d.line(120 + 60 * i, 335, 120 + 60 * i, 347, "muted", 3)
        note(d, "水平位移    /    厘米", 48)
        note(
            d,
            {
                0: "15 − 13 = 2 厘米",
                7: "灰色是旧位置，蓝色是当前位置",
                8: "17 − 15 = 2 厘米    ·    越过目标",
            }[j],
        )
    elif j == 1:
        d.line(86, 325, 775, 325, "muted", 4)
        d.line(690, 105, 690, 351, "red", 6)
        d.text(690, 64, "停车线", 35, "red", True)
        for x in [174, 359]:
            d.dot(x, 268, 53, None, "ink", 6)
        d.poly(
            [(174, 268), (236, 180), (290, 268), (174, 268), (322, 183), (359, 268)],
            None,
            "accent",
            8,
        )
        d.line(319, 184, 343, 161, "accent", 8)
        d.line(220, 178, 250, 178, "accent", 8)
        d.arrow(419, 214, 489 + 168 * ramp(t, 0.31, 0.57), 214, "orange", 8)
        d.line(412, 375, 690, 375, "green", 6)
        d.text(549, 409, "2 米", 34, "green", True)
        note(d, "同样的距离，速度越快越要提前刹车", 473)
    elif j in (2, 6):
        x = 230 + 226 * ramp(t, 0.04, 0.55) + 39 * ramp(t, 0.55, 0.89)
        if j == 6:
            x = 290 + 260 * ramp(t, 0.02, 0.32) - 55 * ramp(t, 0.68, 0.91)
            block(d, 600, 232, 42)
            d.line(119, 245, 197, 245, "muted", 20)
            spring(d, 197, 245, x - 197)
            d.line(x, 193, x, 284, "accent", 16)
            if t > 0.31:
                d.arrow(548, 149, 410, 149, "orange", 7)
            note(d, "碰到后，允许手稍稍退让")
        else:
            d.line(633, 102, 633, 347, "muted", 8)
            spring(d, x, 218, 633 - x)
            d.rect(x - 42, 170, 84, 96, "soft", "accent", 6)
            d.arrow(x, 122, x + (633 - x) * 0.64, 122, "green", 7)
            if t > 0.29:
                d.arrow(x, 320, x - 150 + 95 * ramp(t, 0.44, 0.78), 320, "orange", 7)
            note(d, "弹簧把手拉回目标", 58, "green")
            note(d, "向右运动时，阻尼朝左", 402, "orange")
    elif j == 3:
        d.arrow(96, 367, 755, 367, "muted", 4)
        d.arrow(96, 367, 96, 75, "muted", 4)
        d.text(98, 44, "偏差", 33, "ink", True)
        d.text(724, 420, "时间", 34, "ink", True)
        pts = [(96 + 6 * i, 192 + 114 * ramp(i, 60, 100)) for i in range(101)]
        k = int(100 * ramp(t, 0.04, 0.9))
        d.poly([(96, 367)] + pts[: k + 1] + [(pts[k][0], 367)], "soft", None)
        d.poly(pts[: k + 1], None, "accent", 6)
        d.line(*pts[k], pts[k][0], 367, "green", 5)
        d.dot(*pts[k], 10, "accent")
        if t > 0.36:
            d.text(280, 273, "积累的偏差", 34, "accent", True)
        if t > 0.64:
            d.text(583, 171, "变化快慢", 35, "orange", True)
        note(d, "当前值、累计量和变化快慢")
    elif j == 4:
        for k, (label, val, c) in enumerate([("请求", 10, "orange"), ("实际", 4, "green")]):
            y = 173 + k * 135
            d.text(99, y, label, 37, "ink", True)
            w = 49 * val * ramp(t, 0.44 + 0.14 * k, 0.72 + 0.13 * k)
            d.rect(167, y - 26, w, 52, c)
            d.text(167 + w + 80, y, str(val) + " 牛米", 35, c, True)
        d.line(363, 89, 363, 368, "muted", 4, True)
        note(d, "电机上限    4 牛米", 53)
        note(d, "前馈先托住，反馈再修正")
    elif j == 5:
        d.arrow(117, 371, 738, 371, "muted", 4)
        d.arrow(420, 371, 420, 56, "muted", 4)
        for sign in (-1, 1):
            k = int(100 * ramp(t, 0.02, 0.7))
            pts = [(420 + sign * i * 2.62, 361 - 247 * (i / 100) ** 2) for i in range(k + 1)]
            d.poly(pts, None, "accent", 6)
            d.dot(*pts[-1], 10, "accent")
        d.text(329, 72, "分数", 37, "ink", True)
        d.text(420, 409, "0", 32, "ink", True)
        d.text(683, 410, "偏差", 34, "ink", True)
        note(d, "偏差平方    ·    偏得越远，分数越高", 475)


def footprint(d, x, y, c):
    d.rect(x - 49, y - 24, 97, 48, "soft", c, 4)
    d.line(x + 16, y - 19, x + 16, y + 19, c, 5)


def walking(d, j, t):
    if j == 0:
        d.rect(560, 47, 230, 347, "soft", "muted", 5)
        d.text(676, 101, "课桌", 36, "ink", True)
        block(d, 647, 219, 30)
        x = 179 + 375 * ramp(t, 0.14, 0.45) - 147 * ramp(t, 0.54, 0.82)
        c = "green" if t > 0.72 else "orange"
        for y in (147, 292):
            footprint(d, x, y, c)
        d.arrow(x, 219, x + 240, 219, c, 7)
        d.line(407, 65, 407, 378, "green", 3, True)
        note(
            d,
            "太远，够不到"
            if t < 0.26
            else "太近，可能撞到桌沿"
            if t < 0.69
            else "脚与桌沿有空隙，手能碰到方块",
        )
    elif j == 1:
        k = 86 if t < 0.3 else 99 * ramp(t, 0.3, 0.82)
        d.robot("feet", k, 28, 4, 527, 432)
        for i in range(2):
            c = "green" if not i or k >= 72 else "muted"
            footprint(d, 660, 126 + i * 174, c)
            d.text(
                660,
                191 + i * 174,
                "左脚支撑" if not i else "右脚落地" if k >= 72 else "右脚腾空",
                35,
                c,
                True,
            )
        note(d, "G1 模型    ·    支撑转换示意")
    elif j == 2:
        f = ramp(t, 0.19, 0.62)
        x = 420 + 95 * f
        d.rect(102, 210, 636, 44, "soft", "muted", 5)
        for i in range(31):
            d.line(120 + i * 20, 210, 120 + i * 20, 229 if i % 5 else 241, "muted", 3)
        if f > 0:
            d.rect(574, 210 - 77 * f, 115, 77 * f, "orange")
        d.poly([(x, 255), (x - 55, 352), (x + 55, 352)], "soft", "green", 5)
        d.dot(x, 232 - 31 * f, 15, "accent")
        d.text(x, 104, "质心", 38, "accent", True)
        d.line(x, 140, x, 180, "accent", 3, True)
        note(d, "多放一块橡皮，平衡点向右移动")
    elif j in (3, 4):
        pts = [(124 + 5.93 * i, 224 - 60 * sin(i * 0.02 * pi)) for i in range(101)]
        k = int(100 * ramp(t, 0.02, 0.9))
        for i in range(3):
            footprint(
                d,
                224 + 196 * i,
                339 if i % 2 == 0 else 123,
                "green" if i < 2 or t > 0.82 else "muted",
            )
        d.poly(pts, None, "line", 5)
        d.poly(pts[: k + 1], None, "accent", 6)
        x, y = pts[k]
        d.dot(x, y, 12, "accent")
        if j == 3:
            d.arrow(x, y, x + 84, y, "green", 6)
            d.arrow(x, y, x, y - 60 * cos(k * 0.02 * pi), "orange", 6)
            note(d, "前后和左右    ·    都要记位置与速度")
        else:
            d.robot("hero", 92 * ramp(t, 0.44, 0.9), 604, 6, 213, 213)
            note(d, "脚印是计划，踩实后才能分担重量")
    elif j == 5:
        clock(d, t, True)
    else:
        k = 51 * ramp(t, 0, 0.4)
        d.robot("hero", k, 0, 8, 416, 416)
        d.dot(421, 232, 12, "accent")
        d.line(421, 85, 421, 376, "muted", 3, True)
        for i, (lab, c) in enumerate([("慢走", "green"), ("快走", "orange")]):
            y = 144 + i * 175
            d.text(509, y - 56, lab, 35, c, True)
            d.arrow(421, y, 421 + (140 + 190 * i) * ramp(t, 0.14, 0.54), y, c, 8)
        note(d, "同一位置    ·    箭头越长，速度越快")


def momentum(d, j, t):
    if j == 0:
        d.robot("hero", 96 * ramp(t, 0, 0.81), 4, 5, 433, 433)
        x = 521 + 139 * ramp(t, 0.08, 0.8)
        d.line(493, 222, 752, 222, "line", 5, True)
        d.dot(x, 222, 18, "accent")
        d.arrow(x + 19, 222, x + 94, 222, "accent", 6)
        d.text(617, 123, "质心", 38, "accent", True)
        note(d, "只看一个点，分不出手臂怎样摆")
    elif j in (1, 2):
        f = ramp(t, 0.21, 0.74)
        x, y = 314, 244
        a = 0.33 * f
        d.dot(x, y, 136, "soft", "muted", 5)
        d.line(x, y - 159, x, y + 160, "line", 3, True)
        d.line(x - 138 * sin(a), y + 138 * cos(a), x + 138 * sin(a), y - 138 * cos(a), "orange", 7)
        shoulders = []
        for sign in [-1, 1]:
            s = (x + sign * 78 * cos(a), y + sign * 78 * sin(a))
            h = (s[0] - 131 * sin(0.96 * f), s[1] - 131 * cos(0.96 * f))
            shoulders.append(s)
            rod(d, s, h)
        rod(d, *shoulders, "orange")
        d.dot(x, y, 38, "bg", "ink", 5)
        arc(d, x, y, 183, pi / 2, pi / 2 + 1.03 * f, "accent")
        arc(d, x, y, 175, 0.88, 0.88 - 1.19 * f, "orange")
        d.text(646, 155, "手臂向左", 37, "accent", True)
        d.text(646, 276, "椅背向右", 37, "orange", True)
        note(d, "从头顶向下看" if j == 1 else "无外力矩时，总角动量保持不变")
    elif j in (3, 4):
        x = 339 + 207 * (ramp(t, 0.51, 0.87) if j == 3 else 1 - ramp(t, 0.32, 0.56))
        force_arm(d, x, False)
        if x > 468:
            arc(d, 339, 199, 80, -0.41, 1.33, "orange")
        note(d, "作用线穿过质心" if x < 370 else "偏离质心    ·    产生力矩")
    elif j == 5:
        for i in range(2):
            x = 134 + 164 * ramp(t, 0, 0.75)
            y = 157 + 205 * i
            d.poly(
                [
                    (x - 33, y - 97),
                    (x, y - 97),
                    (x + 30, y),
                    (x + 207, y),
                    (x + 232, y - 57),
                    (x + 18, y - 57),
                ],
                None,
                "accent",
                7,
            )
            if i:
                for k in range(3):
                    d.rect(x + 52, y - 30 * (k + 1), 122, 24, ["orange", "green", "violet"][k])
            for dx in [43, 181]:
                d.dot(x + dx, y + 21, 16, "bg", "ink", 7)
            d.arrow(x + 248, y - 31, x + 365, y - 31, "green", 7)
            d.text(131, y + 49, "装满书" if i else "空车", 36, "ink", True)
        note(d, "速度相同    ·    总质量越大，线动量越大")
    elif j == 6:
        angular(d, t)
    else:
        d.robot("hero", 68 * ramp(t, 0.1, 0.82), 4, 9, 358, 415)
        d.arrow(338, 218, 421, 218, "muted", 6)
        for k, (c, label) in enumerate([("accent", "线动量"), ("orange", "角动量")]):
            y = 162 + k * 169
            d.text(607, y - 78, label, 37, c, True)
            for i in range(3):
                d.rect(467 + 99 * i, y - 35, 82, 70, "soft", c, 4)
                d.text(508 + 99 * i, y, ["前后", "左右", "上下"][i], 31, c, True)
        note(d, "从全身运动汇总出六项，细节会丢失")


def reach(d, t, back=False, move_block=False):
    # 用等长连杆画出手的行程。尺上零点在手的初始位置，目标距此 8 厘米。
    x = 286 + 240 * (1 - ramp(t, 0.06, 0.54) if back else ramp(t, 0.17, 0.69))
    bx = 670 - 92 * (1 - ramp(t, 0.18, 0.53)) if move_block else 670
    d.line(52, 289, 781, 289, "muted", 4)
    d.line(91, 173, 91, 289, "muted", 22)
    h = (91, 260)
    e = ((x + 91) / 2, 260 - sqrt(max(0, 218**2 - ((x - 91) / 2) ** 2)))
    rod(d, h, e)
    rod(d, e, (x, 260), "green")
    block(d, bx, 260, 28)
    if not move_block:
        ruler(d, 286, 347, 48, 8, 1)
        d.line(526, 104, 526, 339, "muted", 3, True)
        if t > 0.53 and not back:
            d.arrow(526, 183, 670, 183, "orange", 5)
            d.text(600, 133, "差 3 厘米", 33, "orange", True)
    else:
        d.arrow(x + 15, 260, bx - 35, 260, "orange", 5)
        d.text(638, 168, "新位置", 34, "red", True)


def plan(d, j, t):
    if j < 5:
        # 10 像素代表一厘米。虚线为每拍的计划，实线为已经执行的路程。
        base = 78
        a = (0, 20, 40, 50, 60)
        d.line(678, 165, 678, 312, "green", 4, True)
        for k in range(3):
            d.rect(base + k * 200, 186, 200, 120, "soft", "muted", 3)
        for k in [0, 20, 40, 60]:
            d.text(base + k * 10, 357, str(k), 34, "ink", True)
        note(d, "距起点的距离    /    厘米", 43)
        if j <= 2:
            if j == 2 and t > 0.33:
                d.line(base, 282, 678, 282, "orange", 4)
                for k in range(5):
                    d.dot(base + k * 150, 282, 10, "orange")
            d.line(base, 218, 678, 218, "accent", 5, True)
            for k, v in enumerate(a):
                x = base + v * 10
                if j != 2 or t > 0.14:
                    d.dot(x, 218, 10, "accent")
                    d.text(x, 136, "起点" if k == 0 else f"{k} 拍", 31, "ink", True)
            f = 4 * ramp(t, 0.12, 0.81)
            k = min(3, int(f))
            x = base + 10 * (a[k] + (f - k) * (a[k + 1] - a[k]))
            d.dot(x, 218, 16, "accent", "bg", 4)
            note(
                d,
                [
                    "每格 20 厘米，最后一格分两拍走完",
                    "从当前位置出发，虚线表示预测",
                    "快慢不同，经过的地方相同",
                ][j],
            )
        else:
            d.line(base, 206, base + 200, 206, "muted", 4, True)
            d.dot(base + 200, 206, 10, "muted")
            x = base + 250 * (ramp(t, 0.02, 0.49) if j == 3 else 1)
            d.line(base, 278, x, 278, "accent", 7)
            d.dot(x, 278, 13, "accent")
            if j == 3:
                d.text(186, 135, "计划 20", 34, "muted", True)
                if t > 0.42:
                    d.text(391, 135, "实际 25", 34, "accent", True)
                if t > 0.65:
                    d.arrow(x, 255, x + 400, 255, "orange", 6)
            else:
                y = 728 - 50 * ramp(t, 0.26, 0.56)
                d.arrow(x, 143, y, 143, "orange", 6)
                d.text(216, 143, "已走 25", 35, "accent", True)
                d.text(568, 249, "还剩 35" if t > 0.49 else "原计划剩 40", 35, "orange", True)
            note(d, "实线是已经走过的距离" if j == 3 else "从 25 厘米处，按新的速度重新规划")
    elif j == 5:
        x = 96 + 125 * ramp(t, 0.47, 0.75)
        d.rect(x - 17, 130, 534, 207, "soft", "accent", 5)
        for i in range(5):
            c = "green" if i == 0 and t > 0.24 else "accent" if i < 4 or t > 0.54 else "muted"
            d.arrow(96 + i * 125, 207, 207 + i * 125, 207, c, 5)
            d.text(154 + i * 125, 269, f"第 {i + 1} 拍", 31, c, True)
        d.dot(x, 207, 11, "ink")
        d.text(x + 250, 78, "向前看四拍", 36, "accent", True)
        note(d, "执行一拍后，窗口也向前移动一拍")
    elif j == 6:
        for i, lab in enumerate(["左脚", "右脚"]):
            y = 147 + 109 * i
            d.text(91, y, lab, 35, "ink", True)
            for k in range(4):
                c = "green" if not i or k >= 2 else "muted"
                d.rect(154 + 156 * k, y - 36, 138, 72, "soft", c, 4)
                d.text(223 + 156 * k, y, "踩地" if c == "green" else "腾空", 34, c, True)
                if not i:
                    d.text(223 + 156 * k, 61, f"第 {k + 1} 拍", 32, "ink", True)
        d.arrow(166, 343, 451, 343, "muted", 4)
        d.text(309, 388, "右脚地面力为零", 33, "muted", True)
        note(d, "先排好接触时刻，可以简化计算")
    elif j == 7:
        d.arrow(109, 358, 754, 358, "muted", 4)
        d.arrow(109, 358, 109, 69, "muted", 4)
        d.text(105, 45, "位置", 35, "ink", True)
        d.text(713, 403, "时间", 35, "ink", True)
        a = [(113, 345), (270, 250), (427, 162), (584, 119), (741, 101)]
        for p, q in zip(a, a[1:]):
            d.line(*p, *q, "accent", 5, True)
        b = a[:2] + [(427, 216), (584, 170), (741, 130)]
        k = min(4, int(5 * ramp(t, 0.04, 0.64)))
        d.poly(b[: k + 1], None, "orange", 6)
        for p in b[: k + 1]:
            d.dot(*p, 9, "orange")
        d.line(270, 250, 270, 358, "muted", 3, True)
        d.text(270, 400, "开始偏离", 34, "ink", True)
        note(d, "虚线是计划，实线是实际记录")
    else:
        reach(d, t, move_block=True)
        note(d, "停到桌边后，重新量手和方块的距离")


def whole_body(d, j, t):
    if j in (0, 3, 5, 8):
        if j == 0:
            lean = 56 * (ramp(t, 0.02, 0.3) - ramp(t, 0.42, 0.77))
            x = 224 + lean
            d.line(60, 390, 772, 390, "muted", 4)
            d.line(183, 379 - lean * 0.4, 282, 379, "ink", 16)
            rod(d, (223, 371), (227, 246))
            rod(d, (227, 246), (x, 120))
            d.dot(x, 71, 30, "soft", "accent", 5)
            rod(d, (x, 144), (x + 138, 153), "green")
            rod(d, (x + 138, 153), (x + 283, 153), "green")
            d.line(439, 198, 758, 198, "muted", 10)
            d.line(712, 198, 712, 388, "muted", 10)
            block(d, 600, 162, 33)
            note(d, "向前探身，留意脚跟" if t < 0.5 else "脚跟放回地面，再考虑伸手")
        else:
            reach(d, t, j == 8)
            note(
                d,
                {
                    3: "手掌前移距离    /    厘米",
                    5: "最多前移 5 厘米，目标要求至少 8 厘米",
                    8: "先收手，再换一个站位",
                }[j],
            )
    elif j in (1, 7):
        d.robot("hero", 82, 0, 0, 441, 441)
        if j == 1:
            labels = ["脚底支撑", "腰腿配合", "肩肘限位"]
            ys = [371, 223, 122]
        else:
            labels = ["手脚目标", "加速度和力", "电机力矩"]
            ys = [184, 344, 117]
        for i, lab in enumerate(labels):
            if t >= i / 3:
                y = ys[i]
                d.arrow(535, y, 342, y, "green" if i == 0 else "accent", 5)
                d.text(660, y, lab, 35, "ink", True)
        note(d, "从脚到手，检查全身能否配合" if j == 1 else "统一计算，再检查电机力矩上限")
    elif j == 2:
        shoe(d, 419, 160, "green")
        shoe(d, 419 + 190 * ramp(t, 0.32, 0.93), 360, "orange")
        d.text(169, 97, "静止", 37, "green", True)
        d.text(169, 306, "匀速滑动", 36, "orange", True)
        note(d, "两只脚的加速度都为零，只有上面一只停住")
    elif j == 4:

        def pt(x):
            return (123 + x * 73, 360 - 4.24 * (8 - x) ** 2)

        d.rect(123, 82, 365, 278, "soft")
        ruler(d, 123, 360, 73, 8, 1)
        d.arrow(123, 360, 123, 51, "muted", 4)
        d.text(281, 48, "剩余距离的平方", 33, "ink", True)
        d.poly([pt(i / 10) for i in range(81)], None, "line", 5)
        d.poly([pt(i / 10) for i in range(51)], None, "accent", 7)
        d.line(488, 83, 488, 360, "green", 4, True)
        for x, lab, c, start in [(4, "4² = 16", "accent", 0.23), (5, "3² = 9", "green", 0.41)]:
            if t >= start:
                d.dot(*pt(x), 11, c)
                d.text(629, 125 + 77 * (x - 4), lab, 38, c, True)
        note(d, "手向前伸的距离    /    厘米", 473)
    elif j == 6:
        for i, (w, lab, c) in enumerate(
            [
                (644, "脚底摩擦力在上限内", "muted"),
                (456, "保持身体稳定", "green"),
                (238, "尽量伸手", "accent"),
            ]
        ):
            if t >= i * 0.28:
                d.rect(420 - w / 2, 82 + 109 * i, w, 88, "soft", c, 4)
                d.text(420, 126 + 109 * i, lab, 36, c, True)
                if i:
                    d.arrow(420, 166 + 109 * (i - 1), 420, 189 + 109 * (i - 1), c, 4)
        note(d, "在不破坏前面结果的前提下，再往下选")


def draw(d, n, j, t):
    {
        4: geometry,
        5: kinematics,
        6: dynamics,
        7: control,
        8: walking,
        10: momentum,
        11: plan,
        12: whole_body,
    }[n](d, j, t)
