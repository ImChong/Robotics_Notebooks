"""L5–L7 教学图。关节镜头用三维模型，实验图按对应算式或日志绘制。"""

from math import cos, hypot, pi, sin

B, G, R, O, V, M = "accent", "green", "red", "orange", "violet", "muted"


def box(d, x, y, s, c=B, w=190):
    d.rect(x - w / 2, y - 37, w, 74, "soft", c, 3)
    d.text(x, y, s, 37, c, True, limit=w - 15)


def top(d, s, c="ink"):
    d.text(420, 50, s, 41, c, True, limit=790)


def note(d, s, c=B):
    d.text(420, 454, s, 38, c, True, limit=790)


def step(t):
    return min(2, int(3 * t))


def flow(d, words, t, y=250):
    for i, (x, s) in enumerate(zip((140, 420, 700), words)):
        c = B if step(t) == i else M
        if i:
            d.arrow(x - 169, y, x - 115, y, B if 3 * t >= i else "line")
        box(d, x, y, s, c, 211)


def limb(d, pts, c):
    d.poly(pts, None, c, 15)
    for x, y in pts:
        d.dot(x, y, 14, "bg", c, 6)


def clip(d, j, t):
    # 纵轴显示单条样本的代理目标，分别保留有利侧和不利侧。
    pos = j == 4
    c = G if pos else V
    x = lambda r: 100 + (r - 0.5) * 640
    y = lambda r: 375 - (r - 0.5) * 260 if pos else 115 + (r - 0.5) * 260
    cut = lambda r: min(r, 1.2) if pos else max(r, 0.8)
    top(d, "优势 +2    调高小步概率" if pos else "优势 −2    降低小步概率", c)
    d.rect(x(0.8), 90, x(1.2) - x(0.8), 300, "soft")
    d.arrow(88, 390, 784, 390, M, 3)
    d.arrow(88, 390, 88, 82, M, 3)
    for r in (0.6, 0.8, 1, 1.2, 1.4):
        d.line(x(r), 95, x(r), 390, "line", 3, True)
        d.text(x(r), 420, f"{r:.1f}", 32, M)
    d.line(x(0.5), y(0.5), x(1.5), y(1.5), M, 4, True)
    d.poly([(x(r), y(cut(r))) for r in (0.5, 0.8, 1.2, 1.5)], None, c, 8)
    r = (1, 1.4, 1.4)[step(t)] if pos else (1, 0.6, 1.4)[step(t)] if j == 5 else 1.4
    trick = j == 5 and step(t) == 2
    d.dot(x(r), y(cut(r)), 13, O, "bg", 3)
    label = "?" if trick else f"{cut(r) * (2 if pos else -2):.1f}"
    d.text(227, 138 if pos else 332, "得分  " + label, 40, c, True)
    d.text(420, 475, "横轴为概率比    虚线为未裁剪项", 32, M)


def learning(d, j, t):
    k = step(t)
    if j == 0:
        top(d, "编码器这一帧，两个读数相同")
        for i, x in enumerate((225, 610)):
            d.line(x - 160, 363, x + 151, 363, "line", 4)
            limb(d, [(x - 50, 125), (x + 38, 234), (x - 40, 355)], B)
            d.line(x - 40, 355, x + 17, 355, B, 12)
            d.dot(x + 38, 234, 24, None, O, 4)
            d.arrow(x + 75 + (1 - i) * 58, 232, x + 75 + i * 58, 232, G if i else V, 7)
            d.text(x, 411, ("伸膝", "屈膝")[i], 35, G if i else V, True)
        d.text(
            420, 476, ("速度方向相反", "只有角度，无法区分", "相邻两帧    角度差 ÷ 时间差")[k], 35
        )
    elif j == 1:
        top(d, "按策略抽取一个动作")
        for i, (s, c) in enumerate((("大步", V), ("小步", G))):
            x = 235 + 370 * i
            d.line(x - 148, 260, x + 147, 260, "line", 4)
            span = 105 - 50 * i
            for sign in (-1, 1):
                d.line(x + sign * span - 23, 246, x + sign * span + 24, 246, c, 18)
            d.arrow(x - span, 190, x + span, 190, c)
            box(d, x, 341, s, c if not k or i else M)
        note(d, ("每种步幅各占一半", "这次选中小步，仿真推进一拍", "按实际速度和指令的差距评分")[k])
    elif j == 2:
        top(d, "更新这一拍的预期")
        d.line(128, 344, 748, 344, M)
        for i, (x, h, s, c) in enumerate([(240, 160, "原估值", B), (555, 80, "本拍所得", G)]):
            if i <= k:
                d.rect(x - 81, 344 - h, 162, h, c)
                d.text(x, 385, s if i == 0 else "新估计", 35)
                d.text(x + 104, 344 - h / 2, str(h // 40), 40, c, True)
        if k == 2:
            d.rect(474, 104, 162, 160, V)
            d.text(704, 179, "5 × 0.8", 33, V, True)
            d.line(145, 184, 637, 184, "ink", 3, True)
        note(d, ("原先估计 4 分", "眼前得 2 分，后面还值 5 分", "6 − 4 = +2 分")[k])
    elif j == 3:
        top(d, "沿时间累加每拍的误差")
        for i in range(4):
            x = 137 + 187 * i
            active = i == 0 or k > 0
            c = B if active else "line"
            h = 159 * ((1, 0.64, 0.8)[k] ** i)
            if active:
                d.rect(x - 49, 323 - h, 98, h, c)
            d.text(x, 354, ("当前", "+1 拍", "+2 拍", "+3 拍")[i], 33, M)
        d.arrow(51, 325, 789, 325, M, 3)
        d.text(420, 109, ("λ = 0", "例如  λ = 0.8", "λ = 1")[k] + "     折扣 = 0.8", 35)
        note(d, ("只保留当前一步", "权重依次乘以 0.8 × 0.8", "采样截断时，补上末态价值")[k])
    elif j < 6 or k == 0:
        clip(d, j, t)
    else:
        top(d, "同一组策略参数")
        for i, (x, s, c) in enumerate(((150, "样本甲", M), (420, "样本乙", B), (690, "样本丙", V))):
            box(d, x, 145, s, c)
            d.arrow(x, 192, 420 + (i - 1) * 87, 276, c)
        box(d, 420, 325, "策略网络", B, 248)
        note(d, ("", "其他样本也能改变策略", "监测新旧分布差异，必要时早停")[k])


def gait(d, j, t):
    k = step(t)
    if j == 0:
        d.robot("hero", 11 + round(61 * t), 0, 0, 445, 445)
        d.text(220, 465, "G1 关节示意", 33, M)
        for i, s in enumerate(("指令  0.8 米 / 秒", "策略网络", "左膝输出  0.4")):
            if i:
                d.arrow(623, 20 + 158 * i, 623, 54 + 158 * i, B if i <= k else "line")
            box(d, 623, 103 + 158 * i, s, B if i == k else M, 343)
    elif j == 1:
        top(d, "角度相对默认姿势增加")
        x, y = 300, 199
        d.line(x, 90, x, y, "ink", 16)
        for a, c in [(0, "line"), (0.5, M), (0.5 + 0.1 * min(1, 1.5 * t), B)]:
            d.line(x, y, x + 191 * sin(a), y + 191 * cos(a), c, 11)
        d.dot(x, y, 19, "bg", B, 7)
        d.poly([(x + 115 * sin(i / 100), y + 115 * cos(i / 100)) for i in range(61)], None, O, 6)
        d.text(225, 384, "零位", 34, M)
        box(d, 615, 225, ("0.5 弧度", "+0.1 弧度", "0.6 弧度")[k], B, 251)
        note(d, ("左膝的默认角度", "偏移  =  0.4 × 0.25", "目标角度  =  0.5 + 0.1")[k])
    elif j == 2:
        top(d, "单关节演算    力矩 / 牛米")
        for i, (s, val, c) in enumerate([("比例", 10, B), ("扣阻尼", 9, V), ("执行", 8, G)]):
            y = 141 + i * 109
            d.text(111, y, s, 35)
            d.rect(213, y - 21, 500, 42, "alt")
            if k >= i:
                d.rect(213, y - 21, val * 50, 42, c)
                d.text(213 + 50 * val + 46, y, str(val), 40, c, True)
        if k == 2:
            d.line(613, 89, 613, 402, R, 4, True)
        note(
            d, ("角度差 0.1 × 100 = 10", "速度 0.5 × 2 = 1，减去 1", "红线是本例设定的力矩上限")[k]
        )
    elif j == 3:
        top(d, "同样的前进速度")
        for i, (s, c) in enumerate([("走", B), ("跳", O)]):
            y = 222 + 175 * i
            d.text(92, y - 48, s, 40, c, True)
            d.line(155, y, 758, y, "line")
            pts = [
                (163 + 5 * u, y - 65 - (47 if i else 10) * abs(sin(pi * u / 40)))
                for u in range(119)
            ]
            d.poly(pts, None, c, 5)
            d.dot(*pts[round(t * 118)], 12, c)
            if i:
                for h in range(3):
                    d.line(163 + 200 * h, y, 163 + 200 * h + 49, y, c, 13)
            else:
                d.line(163, y, 753, y, c, 13)
        note(
            d,
            ("曲线示意身体的上下起伏", "只按前进速度打分，两者同分", "横线断开处，双脚同时离地")[k],
        )
    elif j == 4:
        top(d, "ANYmal    四足并行仿真")
        for i in range(4):
            for a in range(6):
                x = 93 + 130 * a
                y = 114 + 74 * i
                c = B if i * 6 + a <= round(23 * min(t * 1.8, 1)) else "line"
                d.rect(x - 30, y - 7, 60, 16, c)
                for off in (-23, 23):
                    for delta in (-1, 1):
                        d.poly(
                            [
                                (x + off, y),
                                (x + off + 11 * delta, y + 16),
                                (x + off + 15 * delta, y + 36),
                            ],
                            None,
                            c,
                            4,
                        )
                d.line(x - 49, y + 43, x + 51, y + 43 - 5 * (i + a) % 13, M, 2)
        note(d, ("并行环境示意", "4096 个副本，共用一个策略", "不平地面    约 20 分钟")[k])
    elif j == 5 and k < 2:
        top(d, "学习走路的闭环")
        flow(d, ["策略", "地面接触", "速度评分"], t)
        d.poly([(700, 298), (700, 363), (140, 363)], None, B, 4)
        d.arrow(140, 363, 140, 298, B)
        note(d, ("根据试走记录更新参数", "只改变摩擦，检查适应性")[k])
    else:
        top(d, "前进速度    米 / 秒")
        for i, v in enumerate(("1.0", "0.8", "0.6")):
            y = 130 + 98 * i
            d.text(108, y, v, 33, M)
            d.line(153, y, 661, y, M if i == 1 else "line", 3, True)
        for c, a, b in [(B, 326, 130), (G, 228, 228)]:
            d.line(250, a, 650, b, c, 7)
            d.dot(250, a, 12, c)
            d.dot(650, b, 12, c)
        d.text(719, 130, "甲", 34, B, True)
        d.text(719, 228, "乙", 34, G, True)
        for x, s in [(250, "第一拍"), (650, "第二拍")]:
            d.text(x, 381, s, 34)
        note(
            d,
            "两组均速 0.8，逐拍误差呢？"
            if j == 5
            else (
                "平均绝对误差    甲 0.2，乙 0",
                "还要报告跌倒和停稳时间",
                "另对齐动作进度，比较姿态与滑移",
            )[k],
        )


def cube(d, x, y, c=R, r=32):
    d.rect(x - r, y - r, 2 * r, 2 * r, c)
    d.line(x - r + 6, y - r + 9, x + r - 6, y - r + 9, "bg", 3)


def grip(d, x, y, gap):
    d.line(x, y - 97, x, y - 51, "ink", 15)
    d.poly(
        [(x - gap, y + 14), (x - gap, y - 51), (x + gap, y - 51), (x + gap, y + 14)],
        None,
        "ink",
        13,
    )
    d.rect(x - 22, y - 67, 44, 28, M)


def imitation(d, j, t):
    k = step(t)
    if j == 0:
        d.robot("piper", 62 + round(t * 10), 7, 12, 410, 410)
        d.text(208, 459, "夹爪开合示意", 34, M)
        d.line(588, 80, 588, 381, M, 3, True)
        cube(d, 588, 355, R, 47)
        x = 588 + (85 if k == 2 else 0)
        grip(d, x, 192 + t * 58, 83)
        d.text(622, 50, "中心线", 35)
        if k == 2:
            d.arrow(588, 294, 673, 294, O)
        d.text(614, 460, "偏右 3 毫米" if k == 2 else "沿中心接近", 35, O if k == 2 else B, True)
    elif j in (1, 2):
        top(d, "专家轨迹与试跑轨迹")
        d.rect(88, 164, 663, 76, "soft")
        d.line(98, 202, 735, 202, B, 5, True)
        d.text(667, 132, "专家", 34, B)
        pts = [(100 + 52 * i, 202 + 1.9 * max(0, i - 3) ** 2) for i in range(13)]
        idx = round(min(1, t * 1.6) * 12) if j == 1 else 11
        d.poly(pts[: max(2, idx + 1)], None, O, 6)
        for i in range(idx + 1):
            d.dot(*pts[i], 8, O)
        x, y = pts[idx]
        if j == 2 and k:
            d.arrow(x, y - 14, x, 209, G, 7)
            d.text(x + 76, y - 40, "补标", 35, G, True)
        d.text(235, 309, "策略试跑", 35, O)
        note(
            d,
            ("训练数据集中在浅色区域", "偏出之后，后续动作也可能出错", "平方项给出最坏情况上界")[k]
            if j == 1
            else ("记录新位置", "请专家示范怎样回去", "合并原始示范与纠偏记录")[k],
        )
    elif j == 3:
        top(d, "投球任务示意")
        limb(d, [(138, 339), (181, 233), (238, 271), (267, 182)], B)
        d.dot(178, 154, 37, B)
        d.line(68, 361, 791, 361, "line")
        pts = [
            (274 + i * 4, 168 - 305 * (i / 100) * (1 - i / 100) + 116 * (i / 100))
            for i in range(101)
        ]
        d.poly(pts, None, "line", 5)
        d.dot(*pts[round(min(1, t * 1.5) * 100)], 19, O)
        d.poly([(615, 277), (632, 350), (724, 350), (743, 277)], None, G, 8)
        note(
            d,
            (
                "模仿分    动作与参考有多接近",
                "任务分    球是否投中目标",
                "风格分    状态变化像不像示范",
            )[k],
        )
    elif j in (4, 5):
        top(d, "横向纠偏    单位为毫米")
        d.line(112, 305, 726, 305, M, 4)
        for i in range(-3, 4):
            x = 420 + i * 90
            d.line(x, 302, x, 319, M)
            d.text(x, 356, str(i), 34, M)
        d.line(420, 91, 420, 292, "line", 4, True)
        dev = (0, 2, -2)[k] if j == 5 else 0
        x = 420 + 90 * dev
        grip(d, x, 205, 52)
        cube(d, 420, 267)
        if dev:
            d.arrow(x, 249, 420 + 40 * (1 if dev > 0 else -1), 249, G, 6)
        note(
            d,
            ("左负，右正", "纠偏量 = 系数 × 偏差", "0 × 任意系数 = 0")[k]
            if j == 4
            else ("甲    居中时仍然不动", "乙    偏右 2，向左 2", "乙    偏左 2，向右 2")[k],
        )
    else:
        top(d, "同一批五个起点    毫米")
        for i, v in enumerate((-3, -1, 0, 1, 3)):
            x = 193 + i * 134
            d.text(x, 137, str(v), 36, M)
            for a in (0, 1):
                y = 234 + 112 * a
                show = j == 7 and k >= a
                c = (G if a or abs(v) <= 1 else R) if show else M
                d.dot(x, y, 41, "soft", c, 3)
                d.text(x, y, str(0 if a else v) if show else "?", 38, c, True)
        for y, s in [(234, "甲"), (346, "乙")]:
            d.text(71, y, s, 38, B, True)
        note(
            d,
            ("居中示范的单步误差均为零", "每个起点只允许修正一拍", "最后偏差不超过 1 毫米就通过")[k]
            if j == 6
            else ("甲    3 / 5 通过", "乙    5 / 5 通过", "横向已对准，还要验提起")[k],
        )


def slide(i):
    u = (i - 11) / 61
    return 10.75 * u * u * (3 - 2 * u)


def retarget(d, j, t):
    k = step(t)
    fr = 11 + round(61 * t)
    if j == 0:
        d.robot("hero", fr, 25, 80, 333, 333)
        d.robot("hero", fr, 394, 1, 416, 416)
        d.line(48, 403, 795, 403, "line")
        d.text(191, 458, "原模型", 36, B, True)
        d.text(598, 458, "等比放大 1.25 倍", 36, V, True)
    elif j == 1:
        d.robot("hero", fr, 0, 4, 430, 430)
        d.text(213, 467, "机器人左膝", 34, M)
        x, y = 566, 254
        end = pi * (5 + 170 * t) / 180 - pi / 36
        pts = [(x + 133 * sin(a * pi / 180), y + 133 * cos(a * pi / 180)) for a in range(-5, 166)]
        d.poly(pts, None, "line", 11)
        d.line(x, y, x, y + 140, M, 4, True)
        limb(d, [(x, 127), (x, y), (x + 133 * sin(end), y + 133 * cos(end))], B)
        d.text(657, 57, "关节正向示意", 35)
        d.text(623, 454, ("根坐标", "核对零位", "−5° 至 165°")[k], 36, B, True)
    elif j in (2, 3):
        top(d, "前进方向向右    位移 / 毫米")
        d.line(102, 102, 102, 391, M, 3, True)
        vals = (
            [(0, 43, "原模型   +43", B), (0, 53.75, "放大后   +53.75", V)]
            if j == 2
            else [
                (0, 53.75, "骨盆前进 53.75", V),
                (53.75, 10.75, "脚相对骨盆后退 43", B),
                (0, 10.75, "脚滑 10.75", R),
            ]
        )
        for i, (a, b, s, c) in enumerate(vals):
            y = 164 + i * (156 if j == 2 else 110)
            if i > k:
                break
            d.arrow(102 + a * 11, y, 102 + b * 11, y, c, 9)
            d.text(420, y - 44, s, 35, c, True)
        note(d, ("第 11 帧到第 72 帧", "支撑脚应留在原处")[j - 2], M)
    elif j == 4:
        top(d, "左脚相对起点的位移 / 毫米")
        pts = [(105 + 37 * (i - 11), 380 - 140 * slide(i)) for i in range(11, 28)]
        d.arrow(105, 380, 759, 380, M, 3)
        d.arrow(105, 380, 105, 90, M, 3)
        d.line(105, 240, 751, 240, R, 4, True)
        d.text(65, 240, "1", 34, R)
        d.poly(pts, None, B, 6)
        for ii in [11, 16, 22, 27]:
            d.text(pts[ii - 11][0], 411, str(ii), 33, M)
        i = (11, 22, 23)[k]
        x, y = pts[i - 11]
        d.dot(x, y, 12, G if k < 2 else R)
        if k:
            d.line(x, y, x, 380, M, 3, True)
        d.text(315, 177, "报警阈值 1 毫米", 36, R)
        d.text(420, 471, f"第 {i} 帧    {slide(i):.2f} 毫米", 37, R if k == 2 else G, True)
    elif j == 5:
        d.robot("feet", fr, 3, 14, 440, 440)
        d.text(222, 466, "还原后的脚底", 34, M)
        d.line(457, 361, 804, 361, G, 6)
        limb(d, [(590 + 75 * t, 115), (698, 230), (599, 347)], B)
        d.line(565, 347, 665, 347, G, 13)
        d.text(635, 60, "逆运动学示意", 36)
        d.text(635, 456, ("还原位移", "指定脚底位置", "检查地面间隙")[k], 35, G)
    else:
        top(d, "恒高模型    向前加速")
        d.line(110, 352, 730, 352, M, 5)
        d.line(280, 352, 443, 149, B, 7)
        d.dot(443, 149, 29, V)
        d.line(443, 180, 443, 352, V, 3, True)
        d.arrow(493, 149, 705, 149, G, 7)
        d.dot(443, 352, 10, V)
        d.dot(280, 352, 12, B)
        d.text(238, 397, "零力矩点", 34, B, True)
        d.text(493, 397, "质心投影", 34, V, True)
        d.text(
            421,
            467,
            ("质心投影在前", "上图讲原理，动画未测地面力", "另做动力学仿真，核对限幅")[k],
            32,
            M,
        )


# feedback, seed 10, delayed；每五拍保留一个位置误差样本，单位 mm。
ERROR = (
    1.43,
    1.19,
    0.96,
    0.66,
    0.46,
    0.45,
    0.39,
    0.32,
    0.19,
    0.04,
    0.07,
    1.96,
    8.65,
    20.96,
    37.57,
    54.65,
    67.28,
    71.97,
    70.09,
    63.2,
    50.36,
    38.11,
    31.28,
    32.06,
    38.82,
    46.71,
    51,
    52.16,
    51.13,
    48.08,
    42.52,
    35.26,
    28.04,
    21.55,
    16.29,
    12.18,
    8.99,
    6.55,
    4.65,
    3.46,
    2.63,
    1.88,
    1.37,
    1.13,
    0.93,
    0.78,
    0.58,
    0.45,
    0.3,
    0.2,
    0.1,
)


def transfer(d, j, t):
    k = step(t)
    if j == 0:
        top(d, "质心位置误差 / 毫米    延迟组")
        for a in (0, 20, 40, 60):
            y = 363 - 3.65 * a
            d.text(65, y, str(a), 33, M)
            d.line(113, y, 764, y, "line", 3)
        pts = [(113 + 13 * i, 363 - 3.65 * v) for i, v in enumerate(ERROR)]
        d.poly(pts, None, R, 5)
        for a in range(6):
            d.text(113 + a * 130, 397, str(a) + " s", 32, M)
        i = round(t * 50)
        d.dot(*pts[i], 11, B)
        note(d, f"{i / 10:.1f} 秒     位置误差 {ERROR[i]:.2f} 毫米")
    elif j == 1:
        for x, c, name, tick in [(216, B, "控制时刻", 50), (624, O, "采样时刻", 42)]:
            if not k:
                tick = 48 if t < 1 / 6 else 49
            d.text(x, 47, name, 38, c, True)
            d.dot(x, 222, 132, "alt", "line")
            for i in range(50):
                a = 2 * pi * i / 50
                r = 105 if i % 5 == 0 else 117
                d.line(
                    x + r * sin(a),
                    222 - r * cos(a),
                    x + 127 * sin(a),
                    222 - 127 * cos(a),
                    M,
                    4 if i % 5 == 0 else 2,
                )
            if k and x == 624:
                pts = [
                    (x + 94 * sin(i * pi / 25), 222 - 94 * cos(i * pi / 25)) for i in range(42, 51)
                ]
                d.poly(pts, None, R, 7)
            a = 2 * pi * tick / 50
            d.arrow(x, 222, x + 97 * sin(a), 222 - 97 * cos(a), c, 7)
            d.dot(x, 222, 11, c)
            d.text(x, 391, f"{tick / 50:.2f} 秒", 39, c, True)
        d.text(420, 221, "≠" if k else "=", 52, R if k else G, True)
        note(
            d,
            ("每格 20 毫秒，读数一致", "控制时刻 1 秒，样本来自 0.84 秒", "相差 8 格，共 160 毫秒")[
                k
            ],
        )
    elif j == 2:
        top(d, "一秒时刻的零力矩点请求 / 毫米")
        d.rect(80, 224, 680, 58, "soft", G, 3)
        for val in (-80, 0, 80):
            x = 420 + val * 4.25
            d.line(x, 207, x, 300, G)
            d.text(x, 335, str(val), 34, M)
        for i, (v, c) in enumerate([(-40.21, R), (-11.69, B)]):
            if i > k:
                continue
            x = 420 + 4.25 * v
            d.dot(x, 253, 14, c)
            d.line(x, 237, x, 161, c)
            d.text(x, 121, f"{v:.2f}", 34, c, True)
        note(d, ("故障组读取旧数据", "修复组读取当前数据", "两次请求都在支撑区间内")[k])
    elif j == 3:
        for i, (x, s, vals, threshold) in enumerate(
            [(230, "误差 / 毫米", (31.04, 0.82), 10), (610, "限幅率 / %", (16, 0), 5)]
        ):
            d.text(x, 62, s, 38, "ink", True)
            for a, (v, c) in enumerate(zip(vals, (R, G))):
                xx = x + (-80 if not a else 80)
                h = 188 * v / vals[0]
                d.rect(xx - 51, 355 - h, 102, max(h, 3), c)
                d.text(xx, 321 - h, str(v), 37, c, True)
                d.text(xx, 390, ("故障", "修复")[a], 33, M)
            if k == 2:
                y = 355 - 188 * threshold / vals[0]
                d.line(x - 162, y, x + 153, y, O, 4, True)
        note(d, ("251 个位置样本", "40 / 250 拍触发限幅", "虚线为本实验的验收上限")[k])
    elif j == 4:
        top(d, "固定同一份输入")
        box(d, 420, 143, "离线记录", B, 215)
        for i, x in enumerate((221, 618)):
            c = (G, V)[i]
            d.arrow(420 + (i * 2 - 1) * 55, 188, x, 253, c)
            box(d, x, 314, ("开发程序", "部署程序")[i], c, 240)
        d.text(420, 314, "对比", 34)
        note(d, ("观测字段逐项比对", "对照每个关节的输出", "复查周期和限幅，再做闭环")[k])
    elif j == 5:
        top(d, ("系统辨识", "域随机化", "教师与学生")[k])
        flow(
            d,
            [
                ["实测记录", "估参数", "留出验证"],
                ["采样延迟", "仿真试走", "重训评估"],
                ["教师策略", "示范动作", "学生模仿"],
            ][k],
            t,
        )
        note(d, ("拟合与验证分开", "覆盖合理的参数变化", "学生只能读部署时可用的信号")[k])
    else:
        top(d, "留出测试   ·   五组相同初态")
        for i in range(5):
            x = 270 + 112 * i
            d.text(x, 138, str(i + 10), 34, M)
            for r in (0, 1):
                early = i == 3 or (r and i == 4)
                c = G if k == 2 else O if early and k else R
                d.dot(x, 232 + 107 * r, 34, c)
        for y, s in [(138, "随机种子"), (232, "反馈控制"), (339, "学习策略")]:
            d.text(118, y, s, 34)
        note(
            d, ("故障组    两种控制器均未通过", "橙色代表提前中止", "修复后    各通过 5 个回合")[k]
        )


def pick(d, j, t):
    k = step(t)
    if j == 1:
        top(d, "从相机到机械臂基座")
        d.rect(53, 149, 282, 198, "alt", "line")
        cube(d, 136, 254)
        cube(d, 251, 254, B)
        for x in range(54, 336, 47):
            d.line(x, 149, x, 347, M, 1)
        for y in range(149, 348, 33):
            d.line(54, y, 335, y, M, 1)
        d.dot(136, 254, 9, "bg", O)
        d.arrow(359, 249, 450, 249, B)
        d.rect(546, 122, 89, 51, "ink")
        d.line(590, 173, 513, 357, M, 3, True)
        d.line(590, 173, 737, 357, M, 3, True)
        d.line(458, 357, 782, 357, M, 4)
        d.line(590, 173, 558, 305, B, 5)
        if k:
            cube(d, 558, 331, R, 25)
            d.dot(558, 306, 8, O)
        if k == 2:
            d.arrow(710, 350, 710, 257, G)
            d.arrow(710, 350, 795, 350, G)
        note(d, ("选中红色区域的像素", "结合深度得到表面点", "换到基座坐标系")[k])
    elif j == 3:
        top(d, "臂展检查    单位为毫米")
        x0, y0 = 115, 118
        x, y = 690, 393
        d.line(x0, y0, x0, y, M, 3, True)
        d.line(x0, y, x, y, M, 3, True)
        d.line(x0, y0, x, y, R, 5, True)
        d.dot(x0, y0, 16, B)
        d.text(208, 109, "肩部", 34)
        if k:
            d.text(69, 266, "220", 33, M)
            d.text(390, 421, "460", 33, M)
        if k == 2:
            r = 470 / hypot(460, 220)
            d.line(x0, y0, x0 + r * (x - x0), y0 + r * (y - y0), B, 9)
            d.text(533, 222, "470 < 510", 38, R, True)
        cube(d, x, y, R, 26)
        d.text(687, 465, "红块 700", 34, R)
    elif j == 0:
        d.robot("piper", 62 + round(10 * t), 0, 0, 403, 403)
        d.text(191, 445, "夹爪开合示意", 34, M)
        d.line(376, 341, 807, 341, M, 4)
        x = (455, 455, 728)[k]
        y = (314, 182, 314)[k]
        d.rect(681, 287, 94, 55, "soft", G, 3)
        cube(d, 573, 314, B, 26)
        cube(d, x, y, R, 26)
        grip(d, x, y - 2, 32 if k == 1 else 46)
        d.text(598, 440, ("选红块", "确认提起", "核验落点")[k], 36, G, True)
    else:
        top(d, ("", "", "选物核对", "", "夹爪和物体分开看", "第一次释放", "重新抓取")[j])
        # 240 → 580 毫米的世界横轴；夹爪形状仅为图标。
        pos = lambda a: 100 + (a - 240) * 1.8
        d.line(49, 345, 781, 345, M, 4)
        d.rect(pos(555), 271, 90, 74, "soft", G, 3)
        x = 360
        if j == 5 and k:
            x = 530
        if j == 6:
            x = 530 if k == 0 else 580
        cube(d, pos(450), 319, B, 25)
        cube(d, pos(x), 319, R, 25)
        if j == 2:
            d.rect(pos(450 if k == 2 else 360) - 38, 280, 76, 75, None, O, 5)
            d.text(413, 183, "指令    把红色物体放入目标区", 37)
        elif j == 4:
            gap = (46, 28, 28)[k]
            xx = pos(360 if not k else 390)
            grip(d, xx, (200, 319, 192)[k], gap)
            if k:
                d.arrow(pos(360), 193 if k == 1 else 232, pos(390), 193 if k == 1 else 232, O, 4)
        else:
            grip(d, pos(x), 193, 46)
            if j == 6 and k:
                d.arrow(pos(530), 257, pos(580), 257, G)
        labels = [(240, "基座", M), (x, str(x), R), (450, "450", B), (580, "580", G)]
        for v, s, c in labels:
            if v == 580 and x == 580 and c == G:
                continue
            d.text(pos(v), 386, s, 33, c, True)
        note(
            d,
            {
                2: (
                    "世界坐标    毫米",
                    "相对基座    红 120   蓝 210",
                    "选中蓝块，第一处错误在选物",
                ),
                4: ("接近红块", "抓偏 30 毫米", "手爪已抬升，红块仍在桌面"),
                5: ("目标范围 555 至 605 毫米", "530 毫米，落在区外", "应该去哪里重新抓？"),
                6: (
                    "新位置相对基座 290 毫米",
                    "提起、放入、松开，核验通过",
                    "若连续抓空两次，停止并请求接管",
                ),
            }[j][k],
        )


def draw(d, n, j, t):
    (learning, gait, imitation, retarget, transfer, pick)[n - 13](d, j, t)
