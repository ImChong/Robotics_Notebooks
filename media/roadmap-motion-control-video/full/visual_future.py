"""L8–L12 的图像块、动作序列、模型计时、取放核验与控制日志。"""

from math import pi, sin


def label(d, x, y, s, c="accent", w=180):
    d.rect(x - w / 2, y - 38, w, 76, "soft", c, 3)
    d.text(x, y, s, 37, c, True, limit=w - 14)


def pipeline(d, words, t, y=235):
    for k, (x, s) in enumerate(zip([140, 420, 700], words)):
        if k:
            d.arrow(x - 174, y, x - 118, y, "accent" if t >= k / 3 else "line")
        label(d, x, y, s, "accent" if k <= 3 * t < k + 1 or t == 1 and k == 2 else "muted", 212)


def cube(d, x, y, c="red", r=37):
    d.rect(x - r, y - r, 2 * r, 2 * r, c)
    d.line(x - r + 7, y - r + 8, x + r - 7, y - r + 8, "bg", 3)


def hand(d, x, y, gap=86):
    d.line(x, y - 78, x, y - 36, "ink", 12)
    d.poly(
        [
            (x - gap / 2 - 8, y + 13),
            (x - gap / 2 - 8, y - 36),
            (x + gap / 2 + 8, y - 36),
            (x + gap / 2 + 8, y + 13),
        ],
        None,
        "ink",
        12,
    )
    d.rect(x - 22, y - 53, 44, 27, "muted")


def kettle(d, x, y, r):
    d.dot(x, y, r, "soft", "orange", 5)
    d.dot(x + r, y, r * 0.32, None, "orange", 4)
    d.text(x, y, "水壶", 34, "orange", True)


def slots(d, x, y, c, k):
    d.rect(x, y, 190, 96, "soft", c, 3)
    for i in range(6):
        h = 18 + 8 * ((i * 3 + 2 * k) % 7)
        d.rect(x + 18 + 27 * i, y + 80 - h, 18, h, c)


def table(d, j, t):
    stage = min(2, int(3 * t))
    swap = j == 8 and stage == 1
    blue = (j == 0 and stage == 2) or (j == 8 and stage == 0)
    a, b = (403, 211) if swap else (211, 403)
    d.rect(45, 148, 750, 230, "alt", "line")
    cube(d, a, 278)
    cube(d, b, 278, "accent")
    d.rect(632, 225, 119, 106, "soft", "green", 3)
    d.text(691, 278, "目标框", 34, "green")
    if j == 1:
        for x in range(45, 796, 75):
            d.line(x, 148, x, 378, "muted", 2)
        for y in range(148, 379, 57):
            d.line(45, y, 795, y, "muted", 2)
        if stage:
            d.rect(195, 262, 75, 57, None, "orange", 5)
            d.arrow(234, 322, 234, 409, "orange")
        d.text(420, 73, "桌面照片分成小格子", 41, "ink", True)
        d.text(420, 454, "拿   ｜   红色   ｜   方块" if stage == 2 else "每格用一串数表示", 39)
        return
    c = "accent" if blue else "red"
    label(d, 309, 70, "拿蓝色方块" if blue else "拿红色方块", c, 256)
    x = b if blue else a
    if j == 0:
        d.dot(x, 278, 68, None, c, 4)
        d.text(
            420, 444, "只换一个字，目标从左边换到了右边" if blue else "左边是红色，右边是蓝色", 37
        )
    elif stage < 2:
        hand(d, x, 226)
        d.text(420, 445, "位置调换，选中的仍是红色" if swap else "记录夹爪最后伸向哪边", 36)
    else:
        d.arrow(211, 125, 211, 150, "red")
        kettle(d, 211, 194, 40)
        d.text(420, 457, "夹爪靠近时，水壶挡住了路", 35)


def image_text(d, j, t):
    stage = min(2, int(t * 3))
    if j in (0, 1, 8):
        table(d, j, t)
    elif j == 2:
        d.text(420, 51, "一份输入   ·   一个 token", 40, "ink", True)
        for k, (x, name, c) in enumerate(
            [(161, "图像格", "red"), (420, "词", "accent"), (679, "关节角", "violet")]
        ):
            if stage >= k:
                if k == 0:
                    cube(d, x, 157, c, 39)
                elif k == 1:
                    label(d, x, 157, "红色", "red")
                else:
                    d.poly([(x - 68, 183), (x - 27, 120), (x + 54, 165)], None, c, 17)
                    d.dot(x - 27, 120, 16, "bg", c, 5)
                d.arrow(x, 215, x, 275, c)
                slots(d, x - 95, 286, c, k)
            d.text(x, 434, name, 36, c if stage >= k else "muted", True)
    elif j == 3:
        label(d, 133, 245, "红色 → Q", "red", 201)
        for i, (y, c) in enumerate([(132, "red"), (356, "accent")]):
            cube(d, 718, y, c)
            d.arrow(664, y, 594, y, c)
            label(d, 466, y - 44, "匹配线索 K", c, 221)
            label(d, 466, y + 44, "取回内容 V", c if stage == 2 else "muted", 221)
            if stage:
                d.arrow(245, 245, 342, y - 44, c, 7 if not i else 4)
        d.text(420, 467, "按词卡的要求，从图像卡里取信息", 34, "muted")
    elif j == 4:
        d.text(420, 48, "同一次查询   ·   两个匹配分数", 38, "ink", True)
        for k, (x, c) in enumerate([(276, "red"), (615, "accent")]):
            d.text(x, 122, "1 + 1 + 0 + 0" if not k else "0 + 0 + 0 + 0", 36, c, True)
            d.text(x, 180, "=  2" if not k else "=  0", 39, c, True)
            if stage:
                d.arrow(x, 212, x, 251, c)
                d.text(x, 290, "2 ÷ 2 = 1" if not k else "0 ÷ 2 = 0", 36, c, True)
            if stage == 2:
                d.text(x, 366, "取指数  ≈ 2.72" if not k else "取指数  = 1", 34, c)
                label(d, x, 446, "约 73%" if not k else "约 27%", c, 192)
    elif j == 5:
        d.text(420, 58, "把注意力分成十份   ·   近似示意", 39, "ink", True)
        for k, (y, num, c) in enumerate([(172, 7, "red"), (331, 3, "accent")]):
            if stage >= k:
                d.text(122, y, "拿蓝的" if k else "拿红的", 37, c, True)
                for i in range(10):
                    d.rect(221 + i * 57, y - 31, 50, 62, "red" if i < num else "accent")
                d.text(221 + num * 28.5, y + 66, f"{num} 份", 34, "red", True)
                d.text(506 + num * 28.5, y + 66, f"{10 - num} 份", 34, "accent", True)
        d.text(420, 464, "左边的图片卡", 34, "red", True, "right")
        d.text(475, 464, "右边的图片卡", 34, "accent", True, "left")
    elif j == 6:
        d.text(
            420,
            51,
            ["同一串图像卡互相看", "文字去另一串里查图像", "多组同时计算，再合并"][stage],
            39,
            "ink",
            True,
        )
        if stage == 2:
            label(d, 125, 254, "卡片组")
            for i, y in enumerate([128, 254, 380]):
                label(d, 420, y, f"第 {i + 1} 组", "violet")
                d.arrow(231, 254, 317, y)
                d.arrow(523, y, 610, 254, "green")
            label(d, 711, 254, "合并", "green")
        else:
            for k, x in enumerate([157, 420, 683]):
                slots(d, x - 95, 124, ["red", "orange", "accent"][k], k)
            if stage == 0:
                d.arrow(311, 183, 255, 183)
                d.arrow(529, 183, 581, 183)
                d.text(420, 356, "查询、键和值都来自图像", 37, "accent", True)
            else:
                label(d, 420, 390, "红色", "red")
                for x in [157, 420, 683]:
                    d.arrow(420, 336, x, 230, "accent")
    else:
        d.text(420, 58, "Transformer   ·   一层中的两次相加", 39, "ink", True)
        for k, (x, name, c) in enumerate([(148, "注意力", "accent"), (555, "小网络", "violet")]):
            col = c if not k or stage == 2 else "muted"
            label(d, x, 217, name, col, 179)
            d.arrow(x + 100, 217, x + 189, 217, col)
            d.dot(x + 226, 217, 35, "soft", col, 4)
            d.text(x + 226, 217, "+", 47, col, True)
            if stage >= k + 1:
                d.poly(
                    [(x - 116, 217), (x - 116, 355), (x + 226, 355), (x + 226, 282)],
                    None,
                    "green",
                    5,
                )
                d.arrow(x + 226, 283, x + 226, 260, "green")
        d.arrow(32, 217, 55, 217, "muted", 4)
        d.arrow(413, 217, 457, 217, "muted")
        d.text(420, 445, "下方支路保留输入，送到加号处", 36, "green", True)


def strip(d, y, count, k, active=True):
    for i in range(16):
        x = 153 + i * 40
        d.rect(x, y, 34, 51, "accent" if active and i < count else "line")
    d.text(88, y + 25, k, 34, "ink", True)


def route(d, t, j):
    stage = min(2, int(t * 3))
    kettle(d, 420, 244, 74)
    d.dot(88, 244, 11, "ink")
    moved = j == 7 and stage == 2
    cube(d, 745, 342 if moved else 244, "red", 28)
    if moved:
        d.rect(717, 216, 56, 56, None, "muted", 3)
        d.arrow(745, 278, 745, 308, "red")
    for sign in [-1, 1]:
        if sign == 1 and (j == 1 or (j == 7 and stage)):
            continue
        if stage == 0 and j == 0:
            continue
        pts = [(88 + 41 * i, 244 + sign * 152 * sin(i * pi / 15)) for i in range(16)]
        c = "accent" if sign == -1 else "green"
        if j != 1 or stage == 2:
            d.poly(pts, None, c, 5)
        if j in (1, 7):
            for i, (x, y) in enumerate(pts):
                d.dot(x, y, 9, c if j == 1 or i < 8 else "line")
            if j == 7 and stage:
                d.dot(*pts[7], 38, None, "green", 5)
    if j == 0 and stage == 2:
        d.line(88, 244, 346, 244, "red", 5, True)
        d.dot(346, 244, 10, "red")
    d.text(
        420,
        456,
        {
            0: "两条示范路线的正中间是水壶",
            1: "16 个目标，连成一串动作",
            7: "前 8 步已走，后 8 步要随目标更新",
        }[j],
        36,
        "red" if not j else "ink",
    )


def actions(d, j, t):
    stage = min(2, int(t * 3))
    if j in (0, 1, 7):
        route(d, t, j)
    elif j == 2:
        d.text(
            420,
            58,
            ["示范   ·   加一点随机干扰", "练习辨认偏移", "从随机点出发，反复去噪"][stage],
            39,
            "ink",
            True,
        )
        base = [(68 + 47 * i, 307 - 130 * sin(i * pi / 15)) for i in range(16)]
        noise = 84 * (1 - t * 0.92) if stage == 2 else 61
        pts = [(x, y + noise * sin(4 * i + 1.4)) for i, (x, y) in enumerate(base)]
        for (x, y), (_, yy) in zip(base, pts):
            if stage < 2:
                d.dot(x, y, 8, "green")
                d.line(x, y, x, yy, "muted", 3, True)
            d.dot(x, yy, 10, "accent")
        d.poly(pts, None, "accent", 4)
        d.text(
            420, 450, "绿点是示范，蓝点受到干扰" if stage < 2 else "蓝点逐渐排成一条绕行路线", 35
        )
    elif j in (3, 4):
        d.text(420, 53, "每个点代表一整串动作", 40, "ink", True)
        d.line(120, 342, 716, 129, "line", 5, True)
        d.dot(120, 342, 13, "violet")
        d.dot(716, 129, 13, "green")
        d.text(119, 393, "随机草稿", 33, "violet")
        d.text(716, 82, "示范", 34, "green")
        if j == 3:
            d.poly([(120, 342), (716, 129)], None, "muted", 4)
            x = 182 + 348 * t
            y = 342 - (x - 120) * 213 / 596
            d.dot(x, y, 12, "accent")
            if stage:
                d.arrow(x, y, x + 125, y - 44.67, "accent", 7)
        else:
            end = max(2, min(20, int(27 * t)))
            path = [
                (120 + i * 29.8, 342 - i * 10.65 - 93 * sin(i * pi / 20)) for i in range(end + 1)
            ]
            d.poly(path, None, "accent", 6)
            for i in range(2, end + 1, 3):
                d.arrow(*path[i - 2], *path[i], "accent", 7)
        d.text(420, 456, "训练时，可以沿直线画箭头" if j == 3 else "生成时，草稿可能沿曲线变化", 36)
    elif j == 5:
        d.text(420, 58, "DiT   ·   让动作卡读图文信息", 39, "ink", True)
        strip(d, 132, 16, "动作")
        if stage:
            for x in [170, 290, 490, 730]:
                d.arrow(410, 231, x, 191, "violet", 4)
            d.text(420, 272, "前后动作彼此协调", 35, "violet", True)
        if stage == 2:
            label(d, 251, 407, "水壶位置", "orange", 203)
            label(d, 593, 407, "拿红色方块", "red", 228)
            for x in [251, 593]:
                d.arrow(x, 357, x, 307, "accent")
    else:
        d.text(420, 59, "同一次预测   ·   16 步", 43, "ink", True)
        for i, num in enumerate((1, 8, 16)):
            strip(d, 128 + i * 102, num, f"{num} 步", stage >= i)
        d.text(420, 449, "蓝色格走完后，重新拍照", 36, "accent")


def times(d, x0, x1, y, n, t, major):
    d.line(x0, y, x1, y, "line", 4)
    for a in range(n + 1):
        x = x0 + (x1 - x0) * a / n
        c = "accent" if a <= n * t else "line"
        size = 24 if a % major == 0 else 13
        d.line(x, y - size, x, y + size, c, 5 if size == 24 else 3)


def clocks(d, j, t):
    stage = min(2, int(t * 3))
    if j == 0:
        d.text(420, 59, "原计划指向旧位置", 41, "ink", True)
        strip(d, 129, 16, "计划")
        strip(d, 230, 8, "已走")
        strip(d, 331, 0, "作废")
        if stage:
            for i in range(8, 16):
                d.rect(153 + 40 * i, 331, 34, 51, "red")
        d.text(420, 449, "重新拍照，换掉第 9 至 16 步", 36, "red")
    elif j == 1:
        d.text(420, 54, "VLA   ·   视觉语言动作模型", 39, "ink", True)
        for i, (x, s) in enumerate([(150, "新照片"), (420, "拿红色"), (690, "当前姿势")]):
            if not i:
                cube(d, 115, 160, "red", 27)
                cube(d, 188, 128, "accent", 27)
            elif i == 1:
                label(d, x, 145, "拿红色", "red", 192)
            else:
                d.robot("piper", 62, 593, 47, 194, 194)
            d.arrow(x, 228, x, 279, "accent" if i <= stage else "line")
        d.rect(85, 286, 670, 71, "soft", "accent", 3)
        d.text(420, 321, "根据图像、指令和姿势修改计划", 36, "accent", True)
        if stage == 2:
            d.arrow(420, 363, 420, 399)
            d.text(420, 446, "一串新动作", 36, "green", True)
    elif j == 2:
        for i, (y, s) in enumerate([(153, "新照片"), (343, "拿红色")]):
            label(d, 133, y, s, "accent" if not i else "red", 189)
            d.arrow(238, y, 309, 245)
        label(d, 420, 245, "图文模型", "violet", 203)
        d.arrow(529, 245, 603, 245, "green")
        label(d, 711, 245, "动作头", "green")
        if stage == 2:
            d.arrow(711, 294, 711, 356, "green")
            d.text(711, 402, "新路线", 36, "green", True)
        d.text(420, 62, "图文线索交给动作头", 41, "ink", True)
    elif j in (3, 4):
        d.text(
            420, 50, "π₀   ·   同一串卡片" if j == 3 else "GR00T N1   ·   两个网络", 39, "ink", True
        )
        if j == 3:
            for i, (x, w, s) in enumerate(
                [(142, 200, "照片和词"), (406, 182, "关节角"), (684, 218, "动作草稿")]
            ):
                label(d, x, 148, s, "accent" if not i else "violet", w)
                d.arrow(x, 197, x, 240, "muted")
            d.rect(42, 251, 751, 77, "soft", "muted")
            d.line(263, 251, 263, 328, "muted", 3)
            d.text(155, 290, "图文网络", 35, "accent")
            d.text(567, 290, "动作专家", 36, "violet", True)
            d.arrow(460, 290, 278, 290, "accent")
        else:
            label(d, 200, 157, "图文网络", "accent", 240)
            label(d, 640, 157, "动作网络", "violet", 240)
            d.arrow(200, 202, 200, 244)
            label(d, 200, 295, "中间层信息", "accent", 242)
            d.arrow(328, 295, 514, 295, "accent")
            d.text(420, 250, "交叉注意力", 32, "accent")
            label(d, 640, 295, "扩散变换器", "violet", 242)
            d.arrow(640, 200, 640, 246, "violet")
        if stage == 2:
            d.arrow(557, 343, 557, 395)
            d.text(420, 440, "流匹配   →   新动作块", 38, "green", True)
    elif j == 5:
        d.text(420, 62, "π₀.₅   ·   先确定小任务", 40, "ink", True)
        label(d, 420, 157, "收拾桌子", "accent", 240)
        d.arrow(420, 207, 420, 243)
        label(d, 420, 292, "拿红色方块", "red" if stage else "muted", 285)
        if stage == 2:
            for x, s in [(150, "伸手"), (420, "合拢"), (690, "抬起")]:
                d.arrow(420, 340, x, 393, "green")
                label(d, x, 440, s, "green", 180)
    elif j == 6:
        d.text(420, 57, "一次计划 50 步，先走前 25 步", 39, "ink", True)
        for i in range(50):
            d.rect(46 + i * 15, 142, 11, 74, "accent" if i < 25 else "line")
        for x, s in [(48, "0"), (421, "25 步"), (781, "50 步")]:
            d.text(x, 262, s, 33)
        d.arrow(48, 326, 420, 326, "accent", 6)
        d.text(231, 373, "半秒", 36, "accent", True)
        if stage:
            d.arrow(421, 326, 792, 326, "green", 6)
            d.text(606, 373, "新计划的前半段", 34, "green")
        d.text(420, 456, "前后两段加起来，刚好一秒", 36, "ink")
    else:
        d.robot("piper", 62 + 10 * t, 0, 58, 320, 320)
        d.text(161, 405, "动作示意", 32, "muted")
        for i, (y, name) in enumerate([(104, "重算"), (239, "发送"), (374, "纠偏")]):
            d.text(368, y, name, 34, "ink", True)
            if i == 2:
                d.line(443, y, 799, y, "line", 4, True)
                d.text(621, y - 40, "单独测量", 32, "muted")
            else:
                times(d, 443, 799, y, 2 if not i else 50, t, 1 if not i else 25)
        d.text(620, 452, "一秒内的节拍示意", 33, "muted")


def world(d, j, t):
    stage = min(2, int(t * 3))
    if j == 0:
        d.text(420, 51, "先比较两种拿法", 41, "ink", True)
        for k, x in enumerate([225, 615]):
            d.line(x - 155, 359, x + 155, 359, "muted", 4)
            d.poly(
                [(x - 66, 192), (x + 66, 192), (x + 54, 358), (x - 54, 358)], "soft", "accent", 5
            )
            d.line(x - 64, 204, x + 64, 204, "accent", 4)
            hand(d, x + 100 * k, 178, 145)
            d.text(
                x, 420, "对准杯口" if not k else "偏到一边", 35, "green" if not k else "red", True
            )
            if stage:
                d.arrow(x, 321, x, 240, "green" if not k else "red")
                if k:
                    d.line(x - 32, 249, x + 32, 314, "red", 6)
    elif j == 1:
        for k, txt in enumerate(["对准", "偏开"]):
            x = 221 + k * 398
            d.text(x, 67, txt, 38, "ink", True)
            d.line(x - 171, 381, x + 171, 381, "ink", 4)
            cube(d, x, 344 - min(1, t * 1.4) * 99 * (1 - k))
            hand(d, x + 138 * k, 319 - min(1, t * 1.4) * 99, 84)
        d.text(420, 452, "同起点的两种预期后果", 36, "muted")

    elif j == 2:
        d.text(420, 56, "在电脑里计算夹持力", 39, "ink", True)
        cube(d, 420, 264, "red", 95)
        for s in [-1, 1]:
            x = 420 + s * 122
            d.rect(x - 27, 150, 54, 215, "alt", "ink", 4)
            d.arrow(x + 146 * s, 260, x + 39 * s, 260, "accent", 7)
            d.arrow(420 + s * 95, 260, 420 + s * 25, 260, "ink", 6)
            d.dot(420 + s * 95, 260, 9, "orange")
            if t > 0.36:
                d.arrow(420 + s * 95, 248, 420 + s * 95, 180, "green", 6)
        d.text(420, 436, "向内夹紧，摩擦力阻止下滑", 36, "muted")

    elif j == 3:
        d.text(420, 51, "保持位置，改变灯光和桌面", 40, "ink", True)
        for k, (x, name, c) in enumerate(
            [(153, "远近", "muted"), (420, "轮廓", "green"), (688, "新外观", "red")]
        ):
            d.rect(x - 122, 124, 244, 237, ["soft", "alt", "soft"][k], "line")
            if k == 2:
                for ix in range(7):
                    d.line(x - 117 + 32 * ix, 350, x - 77 + 32 * ix, 138, "line", 4)
            if stage >= k:
                d.line(x - 106, 305, x + 106, 305, "muted", 3)
                if k == 1:
                    d.rect(x - 47, 211, 94, 94, None, c, 5)
                else:
                    cube(d, x, 258, c, 47)
            d.text(x, 425, name, 36, c, True)
    elif j == 4:
        for i, name in enumerate(["原始标记", "新画面"]):
            x = 218 + 405 * i
            d.text(x, 67, name, 36, "ink", True)
            d.rect(x - 164, 129, 328, 257, "alt" if i == 0 else "soft", "line")
            d.line(x - 155, 312, x + 155, 312, "muted", 4)
            if i:
                cube(d, x + 76 * t, 260, "red", 51)
            d.rect(x - 51, 209, 102, 102, None, "green", 5)
        d.arrow(389, 258, 448, 258)
        d.text(420, 448, "对照物体边缘与原始标签", 36, "green")

    elif j == 5:
        d.text(420, 55, "红块向右移动   ·   预期落点示意", 38, "ink", True)
        for k, (name, x) in enumerate([("原计划", 275), ("新观测", 478), ("预测位置", 715)]):
            y = 183 + 118 * k
            d.text(118, y, name, 34, "muted")
            d.line(247, y, 766, y, "line", 4)
            d.rect(250, y - 25, 50, 50, None, "muted", 3)
            d.arrow(316, y, 670, y, "muted", 3)
            cube(d, 715, y, "red", 24)
            if t * 3 >= k:
                hand(d, x, y - 9, 64)

    elif j == 6:
        d.text(420, 53, "同一时刻   ·   两个位置", 39, "ink", True)
        d.line(96, 328, 739, 328, "ink", 4)
        d.rect(230, 241, 86, 86, None, "green", 5)
        d.text(273, 378, "预测", 35, "green", True)
        if stage:
            cube(d, 563, 284, "red", 43)
            d.text(563, 378, "实际", 35, "red", True)
            d.line(273, 178, 273, 233, "muted", 3, True)
            d.line(563, 178, 563, 233, "muted", 3, True)
            d.arrow(273, 178, 563, 178)
            d.text(420, 135, "相差 1 厘米", 36, "accent", True)
        d.text(420, 454, "另记是否抓住、计划用了多久", 36, "muted")
    elif stage < 2:
        d.text(420, 52, "物体要跟着夹爪一起移动", 39, "ink", True)
        d.line(82, 387, 767, 387, "ink", 4)
        x = 203 + 365 * max(0, 3 * t - 1)
        y = 349 - 130 * min(1, 3 * t)
        d.rect(537, 363, 134, 23, "soft", "green", 4)
        d.text(604, 440, "目标框", 35, "green")
        hand(d, x, y - 13, 72)
        cube(d, x, y)
    else:
        d.text(420, 51, "预测正确，动作仍可能过期", 39, "ink", True)
        d.arrow(75, 384, 786, 384, "ink")
        for x, y, s in [(304, 266, "计划合拢"), (657, 149, "延迟执行")]:
            d.line(x, y, x, 384, "muted", 3, True)
            d.text(x, 438, s, 34)
        d.line(94, 334, 775, 110, "accent", 5)
        d.rect(281, 243, 46, 46, "bg", "green", 4)
        hand(d, 304, 230 + 25 * t, 79 - t * 32)
        late = min(1, 3 * t - 2)
        cube(d, 304 + 353 * late, 266 - 117 * late, "red", 23)


def jitter(d, t):
    d.text(420, 59, "同样过了二十毫秒", 39, "ink", True)
    for i, a in enumerate([10, 6]):
        y = 170 + 165 * i
        d.text(101, y, "平稳" if not i else "抖动", 36, "ink", True)
        d.line(208, y, 774, y, "muted", 4)
        if not i or t >= 1 / 3:
            for x in [208, 208 + a * 28.3, 774]:
                d.dot(x, y, 12, "accent" if not i else "orange")
            d.text(208 + a * 14.15, y - 44, f"{a} 毫秒", 34, "accent", True)
            d.text(491 + a * 14.15, y - 44, f"{20 - a} 毫秒", 34, "orange" if i else "accent", True)
    d.text(420, 447, "平均间隔 10 毫秒，最长间隔却不同", 36, "muted")


def timing(d, j, t):
    stage = min(2, int(3 * t))
    if j in (0, 1, 2):
        d.text(420, 49, "电脑回放   ·   时间（毫秒）", 38, "ink", True)
        d.line(88, 243, 755, 243, "muted", 3)
        for k in range(30, 71):
            x = 88 + 16.5 * (k - 30)
            d.line(x, 234, x, 252, "muted" if k % 10 == 0 else "line", 3)
            if k % 10 == 0:
                d.text(x, 285, str(k), 33, "ink")
        if j == 1:
            d.rect(253, 130, 396, 54, "line")
            d.rect(253, 130, 396 * min(1, 1.5 * t), 54, "orange")
            d.text(451, 100, "计算用时 24 毫秒", 36, "orange", True)
            d.line(649, 189, 649, 238, "orange", 4, True)
            d.line(583, 123, 583, 242, "red", 4, True)
            d.text(420, 380, "第 60 毫秒，还要等 4 毫秒", 41, "red", True)
            d.text(420, 452, "只能用第 30 毫秒的照片", 34, "ink")
        else:
            d.text(597, 119, "开始 60   →   发出 61", 35, "accent", True)
            d.line(583, 158, 583, 243, "accent", 5)
            d.line(600, 158, 600, 243, "green", 5)
            d.dot(600, 243, 9, "green")
            d.arrow(583, 210, 600, 210, "green", 6)
            if j == 2:
                if t >= 1 / 3:
                    d.arrow(88, 186, 599, 186, "orange", 6)
                    d.text(239, 139, "从拍照开始", 32, "orange")
                    d.text(420, 382, "61 − 30 = 31 毫秒", 44, "red", True)
                else:
                    d.text(420, 382, "61 − 60 = 1 毫秒", 44, "green", True)
                if t >= 2 / 3:
                    d.text(420, 453, "超过 20 毫秒有效期", 36, "red")
            else:
                d.text(420, 379, "61 − 60 = 1 毫秒", 45, "green", True)
                d.text(
                    420, 452, "再看用的是哪张照片" if t > 0.58 else "本轮时限 10 毫秒", 37, "ink"
                )

    elif j == 3:
        clocks(d, 7, t)
    elif j == 4:
        jitter(d, t)
    elif j == 5:
        d.text(420, 53, "从训练电脑到机器人", 40, "ink", True)
        pipeline(d, ["训练完成", "导出模型", "计算动作"], t, 180)
        d.text(420, 273, "ONNX 交换格式", 32, "accent", True)
        if stage == 2:
            d.arrow(700, 230, 700, 333)
            label(d, 700, 392, "控制器", "violet")
            d.arrow(597, 392, 513, 392, "green")
            label(d, 414, 392, "驱动器", "green")
            d.arrow(321, 392, 235, 392, "green")
            label(d, 132, 392, "电机", "green")
    elif j == 6:
        label(d, 420, 65, "同一批输入", "accent", 248)
        for k, (x, c, s) in enumerate([(213, "green", "导出前"), (627, "violet", "导出后")]):
            d.arrow(420, 118, x, 159, c)
            label(d, x, 209, s, c)
            if stage:
                d.text(x, 309, "手腕 10°" if not k else "手腕 11°", 39, c, True)
        if stage == 2:
            d.text(420, 405, "相差 1°", 44, "ink", True)
            d.text(420, 466, "核对容许范围，再做抓取回放", 34, "muted")
    elif j == 7:
        events = [
            ("5", "收到指令", "green"),
            ("25", "超时接管", "red"),
            ("27", "无控制权", "red"),
            ("30", "重新授权", "accent"),
            ("32", "执行新包", "green"),
        ]

        d.text(420, 56, "事件记录   ·   毫秒", 39, "ink", True)
        for i, (stamp, name, c) in enumerate(events):
            x = 89 + 165 * i
            y = 202 if i % 2 else 307
            c = c if i <= 5 * t else "line"
            if i:
                d.arrow(x - 135, 253, x - 32, 253, "muted", 3)
            d.dot(x, 253, 16, c)
            d.text(x, y, stamp, 36, "ink", True)
            d.text(x, y + (50 if y > 250 else -50), name, 33, c, True)
        d.text(420, 446, "控制权由保护程序交还", 37, "muted")

    else:
        for i in range(100):
            x, y = 97 + i % 10 * 37, 70 + i // 10 * 37
            d.dot(x, y, 12, "red" if i < 20 and t >= 0.33 else "line")
        d.text(267, 462, "按结果分组，共 100 次", 33, "muted")
        for y, txt, n, c in [
            (146, "发送超期次数", "0", "green"),
            (344, "指令过期次数", "20", "red"),
        ]:
            d.text(630, y - 49, txt, 34, "ink", True)
            d.text(630, y + 25, n if t > 0.33 or y == 146 else "?", 62, c, True)


def draw(d, n, j, t):
    {19: image_text, 20: actions, 21: clocks, 22: world, 23: timing}[n](d, j, t)
