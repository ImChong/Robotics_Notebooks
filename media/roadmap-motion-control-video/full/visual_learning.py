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


def clip(d, positive, t):
    # 横轴是动作本身的概率。例中原概率为 50%，上下边界是 60% 和 40%。
    c = G if positive else V
    top(d, "小步停稳    逐渐增加机会" if positive else "大步撞桌    逐渐减少机会", c)

    def x(v):
        return 116 + (v - 25) * 12

    def y(v):
        return 373 - (v - 25) * 5 if positive else 118 + (v - 25) * 5

    def bound(v):
        return min(60, v) if positive else max(40, v)

    d.rect(x(40), 92, 240, 298, "soft")
    d.arrow(85, 390, 781, 390, M, 3)
    d.arrow(85, 390, 85, 84, M, 3)
    for r in (30, 40, 50, 60, 70):
        d.line(x(r), 95, x(r), 390, "line", 3, True)
        d.text(x(r), 421, f"{r}%", 32, M)
    d.line(x(25), y(25), x(75), y(75), M, 4, True)
    d.poly([(x(v), y(bound(v))) for v in (25, 40, 60, 75)], None, c, 8)
    v = 50 + (1 if positive else -1) * round(20 * max(0, (t - 0.3) / 0.7))
    d.dot(x(v), y(bound(v)), 13, O, "bg", 3)
    d.text(247 if positive else 579, 132, "这条记录的收益", 33, c, True)
    d.text(
        420,
        473,
        (
            "原来有五成机会",
            "横轴为选这个动作的概率",
            "超过六成，收益不再增加" if positive else "低于四成，收益不再增加",
        )[step(t)],
        36,
        B,
        True,
    )


def desk(d, x, y):
    d.rect(x, y, 207, 23, V)
    for p in (x + 14, x + 174):
        d.rect(p, y + 23, 17, 141, M)
    cube(d, x + 72, y - 29, R, 29)


def learning(d, j, t):
    k = step(t)
    if j == 0:
        top(d, "把最后一步放到电脑里练")
        d.robot("hero", 11 + round(t * 61), 104 + 151 * t, 74, 340, 340)
        desk(d, 556, 237)
        d.line(44, 401, 792, 401, M, 4)
        d.arrow(219, 438, 496, 438, G, 6)
        d.text(668, 449, "走近桌子", 36, G, True)
    elif j == 1:
        top(d, "同一个起点，两种步幅")
        for a, (y, s, c) in enumerate(((163, "大步", V), (321, "小步", G))):
            d.text(106, y, s, 38, c, True)
            target = 610 - 174 * a
            d.line(201, y + 24, 710, y + 24, "line", 5)
            d.line(195, y + 13, 269, y + 13, M, 13)
            d.line(target - 34, y + 13, target + 40, y + 13, c, 13)
            d.arrow(225, y - 52, target, y - 52, c, 6)
            d.text(745, y - 4, "50%", 36, c, True)
        note(
            d, ("看距离和速度，再选动作", "两种步子各有一半机会", "这一趟迈了大步，身体继续向前")[k]
        )
    elif j == 2:
        top(d, "两次试走的记分单")
        for i, (y, label, color, change, total) in enumerate(
            [(177, "大步", R, "碰撞 −5", "−4"), (329, "小步", G, "停稳 +3", "+4")]
        ):
            d.text(94, y, label, 38, color, True)
            box(d, 279, y, "走近 +1", B, 188)
            if k > i:
                d.arrow(388, y, 432, y, color)
                box(d, 555, y, change, color, 200)
                d.text(746, y, total, 52, color, True)
        note(d, ("走近桌子，先加 1 分", "大步  1 − 5 = −4", "小步  1 + 3 = 4")[k])
    elif j in (3, 4):
        top(d, "从同样的位置和速度出发")
        d.line(92, 244, 751, 244, M, 3)
        for i in range(6):
            x = 151 + i * 108
            win = j == 4 or i % 2
            y = 130 if win else 355
            d.rect(x - 34, min(244, y), 68, abs(244 - y), G if win else R)
            d.text(x, 100 if win else 388, "+4" if win else "−4", 34, G if win else R, True)
        d.text(58, 244, "0", 38)
        note(
            d,
            (
                (
                    "一趟的回报 = 各步奖励相加",
                    "一半得到 4 分，一半得到 −4 分",
                    "按原策略出发，平均为 0 分",
                )
                if j == 3
                else ("只看先迈小步的记录", "这里比平均水平高 4 分", "反复探索，比较不同动作")
            )[k],
        )
    elif j == 5:
        top(d, "同一批练习记录，两种用途")
        box(d, 420, 147, "每趟试走记录", B, 298)
        for i, (x, s, c, desc) in enumerate(
            [(216, "估分", V, "估计还能得几分"), (624, "选动作", G, "调整大步和小步的机会")]
        ):
            d.arrow(377 + i * 86, 195, x, 265, c)
            box(d, x, 319, s, c, 198)
            d.text(x, 413, desc, 33, c, i == k)
    elif j < 8:
        clip(d, j == 6, t)
    else:
        top(d, "许多次试走，共用一套规则")
        for i, (x, s, c) in enumerate(((150, "桌边", M), (420, "走道", B), (690, "起点", V))):
            box(d, x, 145, s, c)
            d.arrow(x, 192, 420 + (i - 1) * 87, 276, c)
        box(d, 420, 325, "策略网络", B, 248)
        note(
            d, ("单条记录的收益封顶", "其他记录仍能改变选步概率", "检查改动幅度，必要时暂停更新")[k]
        )


def gait(d, j, t):
    k = step(t)
    if j == 0:
        d.robot("hero", 11 + round(61 * t), 0, 0, 445, 445)
        d.text(220, 465, "G1 关节示意", 33, M)
        for i, s in enumerate(("迈一小步", "策略网络", "左膝输出  0.4")):
            if i:
                d.arrow(623, 20 + 158 * i, 623, 54 + 158 * i, B if i <= k else "line")
            box(d, 623, 103 + 158 * i, s, B if i == k else M, 343)
    elif j == 1:
        top(d, "角度相对默认姿势增加")
        x, y = 300, 199
        d.line(x, 90, x, y, "ink", 16)
        for a, c in [(0, "line"), (pi / 6, M), ((30 + 4 * t) * pi / 180, B)]:
            d.line(x, y, x + 191 * sin(a), y + 191 * cos(a), c, 11)
        d.dot(x, y, 19, "bg", B, 7)
        d.poly([(x + 115 * sin(i / 100), y + 115 * cos(i / 100)) for i in range(61)], None, O, 6)
        d.text(225, 384, "零位", 34, M)
        box(d, 615, 225, ("30 度", "每格 10 度", "34 度")[k], B, 251)
        note(d, ("左膝的默认角度", "0.4 格 × 每格 10 度 = 4 度", "目标角度  =  30 度 + 4 度")[k])
    elif j == 2:
        top(d, ("停在同一个角度", "倒回前一帧，看角度变化", "同样的角度，不同的运动方向")[k])
        for a, x in enumerate((215, 619)):
            angle = (30 if k != 1 else 32 - a * 4) * pi / 180
            limb(
                d,
                [
                    (x, 104),
                    (x, 247),
                    (
                        x - 143 * sin(angle),
                        247 + 143 * cos(angle),
                    ),
                ],
                B,
            )
            d.text(x + 93, 236, str(round(angle * 180 / pi)) + "°", 43, G, True)
            if k == 2:
                d.arrow(x - 113 + 83 * a, 406, x - 30 - 83 * a, 406, V, 6)
            d.text(x, 454, ("这一帧", "前一帧", ("左边正在伸直", "右边正在弯曲")[a])[k], 36)
    elif j == 3:
        top(d, "关节反馈示意    力矩 / 牛米")
        for i, (s, val, c) in enumerate([("按角度", 10, B), ("收力后", 9, V), ("执行", 8, G)]):
            y = 141 + i * 109
            d.text(111, y, s, 35)
            d.rect(213, y - 21, 500, 42, "alt")
            if k >= i:
                d.rect(213, y - 21, val * 50, 42, c)
                d.text(213 + 50 * val + 46, y, str(val), 40, c, True)
        if k == 2:
            d.line(613, 89, 613, 402, R, 4, True)
        note(
            d,
            (
                "角度还差 4 度，电机开始出力",
                "靠近目标时，按转速减小出力",
                "红线是本例设定的力矩上限",
            )[k],
        )
    elif j == 4:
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
    elif j == 5:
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
    else:
        if k == 2:
            d.robot("piper", 62 + round(t * 10), 25, 36, 414, 414)
            cube(d, 623, 363)
            grip(d, 623, 261, 72)
            note(d, "接下来，示范如何抓红方块")
        else:
            d.robot("feet" if k == 0 else "hero", 11 + round(61 * t), 5, 30, 414, 414)
            d.text(605, 134, "支撑脚", 35, B, True)
            d.line(469, 195, 757, 195, B, 13)
            d.text(605, 265, "摆动脚", 35, V, True)
            d.poly([(469 + i * 3, 381 - 66 * sin(pi * i / 96)) for i in range(97)], None, V, 7)
            note(d, ("看两只脚什么时候踩地", "还要看身体能否停稳")[k])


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
        d.robot("piper", 62 + round(t * 10), 7, 12, 409, 409)
        d.text(208, 459, "夹爪开合示意", 34, M)
        d.line(600, 80, 600, 381, M, 3, True)
        cube(d, 600, 346, R, 42)
        grip(d, 600, 211 + 132 * min(1, t * 1.6), 82 - (33 if k == 2 else 0))
        d.text(600, 50, "中心线", 35)
        d.text(605, 460, ("示范", "对准方块", "学习合拢时机")[k], 36, B, True)
    elif j == 1:
        top(d, "按完整录像分组")
        for r, (s, c) in enumerate([("练习", B), ("选版本", V), ("检查", G)]):
            y = 138 + r * 111
            d.text(137, y, s, 37, c, r == k)
            d.rect(246, y - 42, 496, 84, "alt", c, 3)
            for i in range(6):
                x = 289 + i * 81
                cube(d, x, y + 13, R, 10)
                d.line(x - 16, y - 22 + 4 * i, x + 16, y - 22 + 4 * i, c, 4)
                if i:
                    d.line(x - 41, y - 32, x - 41, y + 32, "line", 2)
        note(d, ("第一批用来训练", "另两批分开使用", "同一段的相邻帧放在一起")[k])
    elif j in (2, 3):
        top(d, "夹爪偏右" if j == 2 else "从偏离的位置补充示范")
        dev = (0, 3, 3)[k] if j == 2 else (3, 3, 0)[k]
        d.line(130, 361, 750, 361, M)
        d.line(355, 92, 355, 365, "line", 3, True)
        cube(d, 355, 320, R, 40)
        x = 355 + dev * 66
        grip(d, x, 203 + 44 * k if j == 2 else 204, 68)
        if dev:
            if j == 3:
                d.arrow(x, 252, 355, 252, G, 6)
            else:
                d.arrow(355, 139, x - 21, 139, O, 6)
            d.text(666, 130 if j == 2 else 262, "3 毫米", 35, O if j == 2 else G, True)
        note(
            d,
            (
                ("从正中接近", "从夹爪看，红块在左边", "继续下降会抓空")
                if j == 2
                else ("先记录偏差", "同学示范向左移", "新旧记录放在一起练习")
            )[k],
        )
    elif j in (4, 5):
        top(d, "五个起点    相对红块偏移 / 毫米")
        for i, v in enumerate((-3, -1, 0, 1, 3)):
            x = 168 + i * 142
            d.text(x, 128, str(v), 36, M)
            for a in (0, 1):
                y = 215 + 137 * a
                corrected = j == 5 and a == 1 and k >= 1
                offset = 0 if corrected else v * 11
                c = M if j == 4 else R if abs(offset) > 11 else G
                d.line(x, y - 48, x, y + 48, "line", 2, True)
                cube(d, x, y + 14, R, 13)
                d.poly(
                    [
                        (x + offset - 24, y + 21),
                        (x + offset - 24, y - 18),
                        (x + offset + 24, y - 18),
                        (x + offset + 24, y + 21),
                    ],
                    None,
                    c,
                    6,
                )
        for y, s in [(215, "甲"), (352, "乙")]:
            d.text(65, y, s, 36, B, True)
        note(
            d,
            (
                ("甲不修正，乙向中心修正", "居中时看不出差别", "向左右各增加两个起点")
                if j == 4
                else ("允许偏差 1 毫米", "甲通过 3 次，乙通过 5 次", "横向对准后，还要验提起")
            )[k],
        )
    else:
        top(d, "参考动作与机器人的脚尖轨迹")
        for i, (s, c) in enumerate([("示范", G), ("试走", B)]):
            pts = [(219 + 5 * u, 358 - (171 - 49 * i) * sin(pi * u / 100)) for u in range(101)]
            d.text(115, 139 + 74 * i, s, 35, c, True)
            d.poly(pts, None, c, 6)
            d.dot(*pts[round(t * 100)], 11, c)
        d.line(195, 366, 751, 366, M)
        note(d, ("看示范中的脚怎么动", "比较同一步的抬脚高度", "也可以学习动作的风格")[k])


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
        d.text(623, 454, ("先认骨盆", "核对零位", "−5° 至 165°")[k], 36, B, True)
    elif j in (2, 3):
        big = j == 2
        top(d, "高个子的示范" if big else "短腿照搬腰部位移")
        # 保留相同角度与长度比，腰部前移量相同，缩短后脚底随之漂移。
        u = min(1, t * 1.4)
        length = 1 if big else 0.8
        x = 288 + 150 * u
        y = 371 - 253 * length
        foot = 288 + 150 * u * (1 - length)
        dx = foot - x
        dy = 371 - y
        r = hypot(dx, dy)
        bend = ((154 * length) ** 2 - (r / 2) ** 2) ** 0.5
        knee = (x + dx / 2 + bend * dy / r, y + dy / 2 - bend * dx / r)
        d.line(111, 381, 761, 381, M, 4)
        d.line(288, 91, 288, 389, G, 4, True)
        d.line(288, 371, 347, 371, "line", 14)
        limb(d, [(x, y), knee, (foot, 371)], B)
        d.line(foot, 371, foot + 59, 371, B, 14)
        d.arrow(288, y - 25, x, y - 25, V, 6)
        d.text(628, 149, f"腰向前 {10 * u:.1f} 厘米", 35, V, True)
        d.arrow(x, 336, foot, 336, O, 5)
        d.text(628, 307, "相对腰后退", 34, O)
        d.text(628, 352, f"{length * 10 * u:.1f} 厘米", 36, O, True)
        note(d, "支撑脚留在原地" if big else f"脚向前滑了 {2 * u:.1f} 厘米", G if big else R)
    elif j == 4:
        d.robot("feet", fr, 3, 14, 440, 440)
        d.text(222, 466, "还原后的脚底", 34, M)
        d.line(457, 361, 804, 361, G, 6)
        limb(d, [(590 + 75 * t, 115), (698, 230), (599, 347)], B)
        d.line(565, 347, 665, 347, G, 13)
        d.text(635, 60, "固定脚底反推", 36)
        d.text(635, 456, ("还原位移", "指定脚底位置", "检查地面间隙")[k], 35, G)
    elif j == 5:
        top(d, "对照同一时刻的关节动作")
        for i, (s, c) in enumerate([("计划", B), ("实际", O)]):
            pts = [
                (120 + 6 * u, 347 - 187 * sin(max(0, u - 14 * i) * pi / 100)) for u in range(101)
            ]
            d.text(244 + 348 * i, 102, s, 34, c, True)
            d.poly(pts, None, c, 7)
            d.dot(*pts[round(t * 100)], 12, c)
        x = 120 + 6 * round(t * 100)
        d.line(x, 140, x, 392, M, 3, True)
        note(d, ("先看计划里的脚有没有滑", "对齐时间，看实际跟随", "跟得慢，再查力矩上限")[k])
    else:
        top(d, "同样的脚底姿势，不同的受力")
        for i, x in enumerate((218, 625)):
            d.line(x - 155, 317, x + 155, 317, M, 4)
            d.poly(
                [(x - 116, 305), (x - 116, 248), (x + 74, 248), (x + 118, 284), (x + 118, 305)],
                "soft",
                B,
                5,
            )
            for a in (-1, 1):
                h = 114 if a == 2 * i - 1 else 56
                d.arrow(x + 80 * a, 308, x + 80 * a, 308 - h, G, 7)
            d.text(x, 376, ("脚跟受力大", "脚尖受力大")[i], 36)
        note(d, ("绿色箭头表示地面推力", "单看姿势推不出压力中心", "示意图没有实测地面推力")[k])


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
        top(d, "质心位置的绝对误差 / 毫米")
        for a in (0, 20, 40, 60):
            y = 363 - 3.65 * a
            d.text(65, y, str(a), 33, M)
            d.line(113, y, 764, y, "line", 3)
        pts = [(113 + 13 * i, 363 - 3.65 * v) for i, v in enumerate(ERROR)]
        d.poly(pts, None, R, 5)
        for a in range(6):
            d.text(113 + a * 130, 397, str(a) + " s", 32, M)
        i = round(t * 150) if k == 0 else 50 if k == 1 else round(50 - 33 * min(1, (t - 2 / 3) * 8))
        d.dot(*pts[i], 11, B)
        note(d, f"{i / 10:.1f} 秒     位置误差 {ERROR[i]:.2f} 毫米")
    elif j == 1:
        top(d, "传感器读数与真实位置")
        for i, (s, c) in enumerate([("实际", G), ("读数", O)]):
            y = 161 + 157 * i
            d.text(117, y, s, 36, c, True)
            d.line(208, y + 21, 759, y + 21, M, 3)
            for a in range(25):
                x = 214 + 22 * a
                d.line(x, y + 20, x, y + 38 + (8 if a % 5 == 0 else 0), M, 2)
            x = 225 + (138 if k == 2 and not i else 0) + (11 if k == 1 and i else 0)
            d.rect(x, y - 20, 301, 24, c)
            d.poly([(x + 301, y - 20), (x + 340, y - 8), (x + 301, y + 4)], c, None)
        note(d, ("同一支笔，两次测量", "位置相同，读数有点偏", "笔已经向右移，仍在读旧位置")[k])
    elif j == 2:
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
    elif j == 3:
        top(d, "一秒时刻的压力中心请求 / 毫米")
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
        note(d, ("故障组读取旧数据", "修复组读取当前数据", "两次请求相差约 28.5 毫米")[k])
    elif j == 5 and k == 2:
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
        if k == 2:
            top(d, "全程均方根误差 / 毫米")
            for i, (s, c, w, v) in enumerate(
                [("读旧数据", R, 462, "31.04"), ("修复以后", G, 12.2, "0.82")]
            ):
                y = 178 + i * 157
                d.text(122, y, s, 35, c)
                d.rect(237, y - 29, w, 58, c)
                d.text(300 + w, y, v, 37, c, True)
            note(d, "每拍的偏差都算进去")
        else:
            top(d, "向后 3 毫米和向前 3 毫米")
            d.line(119, 241, 722, 241, M, 4)
            for x, c, s in [(182, O, "−3"), (658, B, "+3")]:
                d.arrow(420, 241, x, 241, c, 7)
                d.text(x, 175, s, 45, c, True)
                if k:
                    d.text(x, 317, "平方后 9", 36, c)
            d.text(420, 319, "0", 36, M)
            note(d, ("直接相加    −3 + 3 = 0", "平方后平均为 9，开方得到 3 毫米")[k])
    elif j == 5:
        top(d, "1.62 秒    请求超出支撑前界")
        d.rect(63, 237, 490, 73, "soft", G, 3)
        d.line(553, 107, 553, 368, G, 4, True)
        d.dot(684, 273, 15, R)
        d.text(680, 167, "请求 210", 37, R, True)
        d.text(405, 350, "边界 200", 36, G, True)
        if k:
            d.arrow(663, 273, 570, 273, O, 6)
            d.dot(553, 273, 14, G)
        note(d, ("压力中心位置 / 毫米    局部放大", "请求被限制在 200 毫米处")[k])
    elif j == 6:
        top(d, "固定同一份输入")
        box(d, 420, 143, "离线记录", B, 215)
        for i, x in enumerate((221, 618)):
            c = (G, V)[i]
            d.arrow(420 + (i * 2 - 1) * 55, 188, x, 253, c)
            box(d, x, 314, ("开发程序", "部署程序")[i], c, 240)
        d.text(420, 314, "对比", 34)
        note(d, ("先检查左右腿顺序", "对照每个关节的输出", "换一段记录，验证延迟估计")[k])
    elif j == 7:
        top(d, "在不同条件下练习")
        for i, c in enumerate((G, B, V)):
            x = 51 + i * 260
            d.robot("hero", 11 + round(61 * t), x, 110, 215, 215)
            d.line(x, 323, x + 210, 323, c, 6)
            for off in range(6 + i * 3):
                q = x + off * 205 / (5 + i * 3)
                d.line(q, 323, q - 9, 338, c, 3)
            d.text(x + 104, 385, ("摩擦小", "摩擦大", "读数晚")[i], 36, c, i == k)
        note(d, ("同一台机器人，换一个地面", "在合理范围内随机选条件", "留出新场景，单独检查")[k])
    else:
        top(d, "两种控制办法，共用五个起点")
        for i in range(5):
            x = 270 + 112 * i
            d.text(x, 138, str(i + 1), 34, M)
            for r in (0, 1):
                c = G if k == 2 else R if k else "line"
                d.dot(x, 232 + 107 * r, 34, c)
        for y, s in [(138, "起点编号"), (232, "反馈控制"), (339, "学习策略")]:
            d.text(118, y, s, 34)
        note(
            d,
            ("同样的起点、脚步和扰动", "同样读旧数据，两组都未通过", "修复后    各通过 5 个回合")[
                k
            ],
        )


def pick(d, j, t):
    k = step(t)
    if j == 2:
        top(d, "从不同角度拍摄同一块标定板")
        for a, theta in enumerate((-0.15, 0.21, -0.05)):
            cx = 157 + 263 * a

            def pt(u, v):
                return cx + u * cos(theta) - v * sin(theta), 240 + u * sin(theta) + v * cos(theta)

            for row in range(5):
                for col in range(5):
                    x, y = (col - 2.5) * 38, (row - 2.5) * 38
                    d.poly(
                        [pt(x, y), pt(x + 38, y), pt(x + 38, y + 38), pt(x, y + 38)],
                        "ink" if (row + col) % 2 == 0 else "bg",
                        M,
                        1,
                    )
            if k >= a:
                for r in range(4):
                    for c in range(4):
                        d.dot(*pt((c - 1.5) * 38, (r - 1.5) * 38), 6, G if a == 2 else O)
            d.text(cx, 386, ("已知格距", "换角度", "留作验证")[a], 34, B if a == k else M, True)
        note(d, ("格子大小已知", "找出每幅图里的格点", "换新照片检查位置误差")[k])
        return
    if j == 5:
        top(d, "ROS 2    让程序互通消息")
        for i, s in enumerate(("相机", "识别目标", "规划动作")):
            x = 143 + i * 276
            box(d, x, 153, s, B if i <= k else M, 209)
            if i:
                d.arrow(x - 161, 153, x - 114, 153, B)
        box(d, 420, 362, "执行动作", G, 219)
        d.poly([(697, 201), (697, 362)], None, B, 5)
        d.arrow(697, 362, 545, 362, B)
        d.text(616, 315, "目标", 32, B)
        d.poly([(296, 362), (147, 362), (147, 251)], None, G, 5)
        d.arrow(147, 251, 654, 251, G)
        d.text(411, 283, "进度与结果", 32, G)
        note(d, ("每个程序负责一件事", "相机持续发布画面", "让执行程序报告进展")[k])
        return
    final = j == 8
    j = (0, 1, None, 2, 3, None, 4, 5 if k < 2 else 6, (2, 3, 4)[k])[j]
    if final:
        k = 2
    if j == 1:
        top(d, "彩色画面与深度信息")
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
        note(d, ("选中红色区域的像素", "结合深度得到表面点", "用多个点估计朝向")[k])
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
                    "从桌边量    单位为毫米",
                    "相对底座    红 120   蓝 210",
                    "选中蓝块，第一处错误在选物",
                ),
                4: ("接近红块", "抓偏 30 毫米", "手爪已抬升，红块仍在桌面"),
                5: ("目标范围 555 至 605 毫米", "530 毫米，落在区外", "重新寻找当前的红块"),
                6: (
                    "新位置相对基座 290 毫米",
                    "提起、放入、松开，核验通过",
                    "确认红块留在框内",
                ),
            }[j][k],
        )


def draw(d, n, j, t):
    (learning, gait, imitation, retarget, transfer, pick)[n - 13](d, j, t)
