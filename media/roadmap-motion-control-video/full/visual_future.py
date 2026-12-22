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


def image_text(d, j, t):
    blue = t >= 0.5
    if j in (0, 1, 6):
        d.rect(45, 148, 750, 230, "alt", "line")
        cube(d, 205, 278)
        cube(d, 411, 278, "accent")
        d.rect(635, 225, 112, 106, "soft", "green", 3)
        d.text(691, 278, "目标", 34, "green")
        if j == 1:
            for x in range(45, 796, 75):
                d.line(x, 148, x, 378, "muted", 2)
            for y in range(148, 379, 57):
                d.line(45, y, 795, y, "muted", 2)
            if t >= 1 / 3:
                d.rect(195, 262, 75, 57, None, "orange", 5)
            d.text(420, 72, "图像块与位置编码", 40, "ink", True)
            if t >= 2 / 3:
                d.arrow(234, 321, 234, 411)
            d.text(420, 446, "切块  →  投影  →  加上位置", 37)
        else:
            c = "accent" if blue else "red"
            label(d, 309, 72, "抓蓝块" if blue else "抓红块", c, 220)
            x = 411 if blue else 205
            if j == 0:
                d.dot(x, 278, 68, None, c, 4)
                d.text(420, 444, "桌面相同，指令只改一个字", 38)
            else:
                hand(d, x, 220)
                d.text(420, 444, "预期目标  →  实际选物  →  提起？", 36)
    elif j == 2:
        label(d, 130, 228, "红 → Q", "red")
        for k, (y, c) in enumerate([(125, "red"), (328, "accent")]):
            cube(d, 710, y, c)
            d.arrow(662, y, 577, y, c)
            label(d, 459, y, "键 K    值 V", c, 204)
            d.arrow(230, 228, 338, y, "accent" if t >= 0.33 else "line")
        d.text(420, 443, "文字提出查询，图像提供键和值", 37)
    elif j == 3:
        d.text(420, 49, "查询 Q = 1     ·     键 K = [ 1, 0 ]", 39, "ink", True)
        for k, (y, title, a, b) in enumerate(
            [
                (147, "点积", "1", "0"),
                (258, "取指数", "2.72", "1"),
                (369, "除以总和", "0.73", "0.27"),
            ]
        ):
            status = k <= 3 * t
            d.text(154, y, title, 36, "ink" if status else "muted")
            for x, s, c in [(407, a, "red"), (647, b, "accent")]:
                label(d, x, y, s if status else "?", c if status else "line")
        d.text(420, 458, "0.73 + 0.27 = 1" if t >= 2 / 3 else "两块图，两个分数", 38, "green")
    elif j == 4:
        w = 0.27 if blue else 0.73
        d.text(
            420, 69, "蓝字查询 −1" if blue else "红字查询 +1", 44, "accent" if blue else "red", True
        )
        d.rect(85, 175, 670 * w, 70, "red")
        d.rect(85 + 670 * w, 175, 670 * (1 - w), 70, "accent")
        d.text(85 + 335 * w, 135, f"{w:.2f}", 37, "red")
        d.text(420 + 335 * w, 135, f"{1 - w:.2f}", 37, "accent")
        d.text(420, 322, f"{w:.2f} × 2   +   {1 - w:.2f} × 6", 44)
        d.text(420, 421, f"≈  {6 - 4 * w:.2f}", 52, "green", True)
    else:
        d.text(420, 52, "缩放点积    Q · K ÷ √d", 42, "ink", True)
        label(d, 131, 216, "归一化", "accent")
        label(d, 708, 216, "相加", "green")
        for y in [132, 216, 300]:
            d.arrow(235, 216, 313, y, "muted", 3)
            d.arrow(524, y, 610, 216, "muted", 3)
            label(d, 420, y, "注意力", "violet" if t >= 1 / 3 else "muted")
        d.poly([(44, 259), (44, 380), (708, 380), (708, 281)], None, "green", 4)
        d.arrow(708, 283, 708, 261, "green")
        d.text(420, 446, "Pre-LN 示例     ·     原输入走下方支路", 33)


def route(d, t, j):
    d.dot(420, 244, 78, "soft", "orange", 5)
    d.dot(494, 244, 26, None, "orange", 5)
    d.text(420, 244, "水壶", 34, "orange", True)
    cube(d, 742, 244, "red", 28)
    d.dot(90, 244, 13, "ink")
    for sign in [-1, 1]:
        y = 244 + sign * 148
        path = [(90, 244), (272, y), (550, y), (704, 244)]
        d.poly(path, None, "accent" if sign == -1 else "green", 6)
    if t >= 0.58:
        x, y = (352, 205) if j == 2 else (342, 244)
        d.line(90, 244, x, y, "red", 5, True)
        d.dot(x, y, 10, "red")
    d.text(420, 451, "示意：左绕也可能擦碰" if j == 2 else "两条路线的平均可能穿过障碍", 36, "red")


def strip(d, y, count, k, active=True):
    for i in range(16):
        x = 153 + i * 40
        color = "accent" if active and i < count else "line"
        d.rect(x, y, 34, 51, color)
    d.text(88, y + 25, k, 34, "ink", True)


def actions(d, j, t):
    if j in (0, 2):
        if j == 2 and t < 0.57:
            d.text(420, 68, "生成中的动作序列", 40, "ink", True)
            pts = [
                (65 + i * 47, 218 + 105 * sin(i * pi / 15) + (1 - 1.6 * t) * 85 * sin(4 * i))
                for i in range(16)
            ]
            d.poly(pts, None, "accent", 5)
            for x, y in pts:
                d.dot(x, y, 8, "accent")
            d.text(420, 445, "从随机噪声逐轮去噪", 36, "muted")
        else:
            route(d, t, j)
    elif j in (1, 5, 6):
        d.text(420, 59, "同一次预测   ·   16 步", 43, "ink", True)
        for i, (num, k) in enumerate(
            zip(
                [1, 8, 16] if j == 5 else [16, 1, 15] if j == 1 else [16, 8, 8],
                ["1 步", "8 步", "16 步"]
                if j == 5
                else ["预测", "执行", "缓存"]
                if j == 1
                else ["预测", "已走", "丢弃"],
            )
        ):
            y = 128 + i * 102
            strip(d, y, num, k, t >= i / 3 or j == 6)
            if i == 2 and j != 5:
                m = 1 if j == 1 else 8
                for p in range(16):
                    d.rect(
                        153 + 40 * p,
                        y,
                        34,
                        51,
                        ("red" if j == 6 else "green") if p >= m and t >= 0.33 else "line",
                    )
        d.text(
            420,
            447,
            ["重新观察后，用新计划替换旧动作", "夹爪偏离时，底层仍可纠正", "第 9 至 16 步不再下发"][
                {1: 0, 5: 1, 6: 2}[j]
            ],
            34,
            "muted",
        )
    elif j == 3:
        d.text(420, 55, "动作序列空间示意", 38, "ink", True)
        d.line(120, 342, 716, 129, "line", 5, True)
        path = [(120 + i * 29.8, 342 - i * 10.65 - 93 * sin(i * pi / 20)) for i in range(21)]
        d.dot(120, 342, 12, "violet")
        d.dot(716, 129, 12, "green")
        d.text(120, 392, "噪声", 33, "violet")
        d.text(716, 78, "示范", 33, "green")
        if t >= 1 / 3:
            end = max(2, min(20, int(t * 21)))
            d.poly(path[: end + 1], None, "accent", 6)
            d.arrow(*path[end - 1], *path[end], "accent")
        d.text(420, 456, "虚线为训练插值，实线示意生成路径", 33)
    else:
        d.text(420, 60, "模型内部的计算", 40, "ink", True)
        pipeline(d, ["观测输入", "生成网络", "动作块"], t, 219)
        d.poly([(477, 177), (477, 123), (359, 123), (359, 153)], None, "violet", 4)
        d.arrow(359, 150, 359, 173, "violet")
        strip(d, 333, 16, "目标")
        d.text(420, 449, "网络求值次数  ≠  下发动作步数", 37, "violet")


def times(d, x0, x1, y, n, t, major):
    d.line(x0, y, x1, y, "line", 4)
    for a in range(n + 1):
        x = x0 + (x1 - x0) * a / n
        c = "accent" if a <= n * t else "line"
        size = 24 if a % major == 0 else 13
        d.line(x, y - size, x, y + size, c, 5 if size == 24 else 3)


def clocks(d, j, t):
    if j == 0:
        d.robot("piper", 62 + 10 * t, 0, 58, 320, 320)
        d.text(158, 405, "接口示意", 32, "muted")
        for i, (y, name) in enumerate([(104, "模型"), (239, "下发"), (374, "反馈")]):
            d.text(368, y, name, 34, "ink", True)
            if i == 2:
                d.line(443, y, 799, y, "line", 4, True)
                d.text(621, y - 40, "周期待测", 32, "muted")
            else:
                times(d, 443, 799, y, 2 if not i else 50, t, 1 if not i else 25)
        d.text(620, 452, "时序示意", 33, "muted")
    elif j in (1, 4):
        d.text(
            420,
            51,
            "π₀    |    同一序列" if j == 1 else "GR00T N1    |    交叉注意力",
            38,
            "ink",
            True,
        )
        for i, (x, txt) in enumerate([(143, "图像指令"), (420, "状态"), (698, "带噪动作")]):
            label(d, x, 154, txt, "accent" if i == 0 else "violet", 214)
            d.arrow(x, 200, x, 254, "muted")
        d.rect(36, 265, 768, 78, "soft", "muted")
        if j == 1:
            d.line(288, 265, 288, 343, "muted", 3)
            d.text(162, 305, "图文骨干", 35, "accent")
            d.text(547, 305, "动作专家", 36, "violet", True)
            d.arrow(431, 305, 312, 305, "accent")
        else:
            d.text(420, 305, "动作网络  DiT", 38, "violet", True)
        if t >= 0.55:
            d.arrow(420, 354, 420, 391)
            d.text(
                420,
                439,
                "50 步动作块" if j == 1 else "L40    BF16    16 步用时 63.9 ms",
                38,
                "green",
                True,
            )
    elif j in (2, 6):
        d.text(420, 51, "π₀   ·   每秒下发 50 步的平台", 38, "ink", True)
        d.text(117, 151, "推理", 36)
        times(d, 221, 799, 151, 2, t, 1)
        for x, s in [(221, "0"), (510, "0.5 秒"), (784, "1 秒")]:
            d.text(x, 213, s, 32, "ink")
        d.text(117, 276, "下发", 36)
        times(d, 221, 799, 276, 50, t, 25)
        d.text(117, 376, "反馈", 36)
        d.line(221, 376, 799, 376, "muted", 3, True)
        d.rect(355, 350, 320, 55, "bg")
        d.text(515, 376, "独立测量", 34, "muted")
        d.text(420, 458, "每用 25 步更新一次" if j == 2 else "每秒约调用 2 次", 39, "green", True)
    elif j == 3:
        d.text(420, 67, "RTX 4090   ·   三幅相机图像", 40, "ink", True)
        x = 55
        for k, (num, name, c) in enumerate(
            [(14, "编码", "cyan"), (32, "观测", "accent"), (27, "动作 × 10", "violet")]
        ):
            w = num * 10
            d.text(x + w / 2, 162, name, 34, c, True)
            d.rect(x, 209, w - 3, 70, c if 3 * t >= k else "line")
            d.text(x + w / 2, 328, f"{num} ms", 36, c, True)
            x += w
        d.text(420, 435, "14 + 32 + 27 = 73 毫秒", 42, "ink", True)
    else:
        d.text(420, 57, "收拾桌子", 42, "ink", True)
        d.arrow(420, 91, 420, 146)
        blue = t >= 0.52
        label(d, 420, 201, "改抓蓝块" if blue else "先拿红块", "accent" if blue else "red", 260)
        for k, c in enumerate(["red", "accent"]):
            y = 316 + 90 * k
            d.text(111, y, "旧任务" if not k else "新任务", 32, c)
            for a in range(10):
                d.rect(228 + a * 53, y - 21, 45, 42, c if bool(k) == blue else "line")
            if not k and blue:
                d.line(224, y + 23, 762, y - 23, "red", 6)


def world(d, j, t):
    if j == 0:
        for k, txt in enumerate(["预测", "接触", "物体位置"]):
            x = 149 + k * 270
            d.rect(x - 120, 58, 240, 352, "alt", "line")
            d.text(x, 103, txt, 35, "accent" if 3 * t >= k else "muted", True)
            d.line(x - 97, 367, x + 97, 367, "ink", 3)
            cube(d, x, 245 if k < 2 else 335, "red", 30)
            if k < 2:
                hand(d, x, 230, 66)
            if k == 1:
                d.arrow(x - 100, 273, x - 45, 273, "orange")
                d.arrow(x + 100, 273, x + 45, 273, "orange")
            if k == 2:
                d.text(x, 232, "离桌？", 35, "muted", True)
        d.text(420, 453, "三类证据示意，分别读取", 35)
    elif j in (1, 3):
        if j == 1:
            for k, txt in enumerate(["对准", "偏开"]):
                x = 221 + k * 398
                d.text(x, 67, txt, 38, "ink", True)
                d.line(x - 171, 381, x + 171, 381, "ink", 4)
                cube(d, x, 344 - min(1, t * 1.4) * 99 * (1 - k))
                hand(d, x + 138 * k, 319 - min(1, t * 1.4) * 99, 84)
            d.text(420, 452, "同起点的两种预期后果", 36, "muted")
        else:
            d.text(420, 49, "故障回放    ·    固定基座", 38, "ink", True)
            d.line(126, 341, 720, 341, "muted", 4)
            cube(d, 289, 303)
            hand(d, 551, 289 - 64 * t, 86 - 32 * t)
            for x, txt in [(289, "360 mm"), (551, "390 mm")]:
                d.line(x, 345, x, 367, "ink", 3)
                d.text(x, 405, txt, 36, "ink", True)
            d.arrow(289, 125, 551, 125, "orange")
            d.text(420, 170, "偏 30 mm", 35, "orange")
            d.text(420, 466, "红块高度仍为零", 35, "red")
    elif j == 2:
        d.text(420, 56, "接触求解示意", 39, "ink", True)
        cube(d, 420, 264, "red", 95)
        for s in [-1, 1]:
            x = 420 + s * 122
            d.rect(x - 27, 150, 54, 215, "alt", "ink", 4)
            d.arrow(x + 146 * s, 260, x + 39 * s, 260, "accent", 7)
            d.arrow(420 + s * 95, 260, 420 + s * 25, 260, "ink", 6)
            d.dot(420 + s * 95, 260, 9, "orange")
            if t > 0.36:
                d.arrow(420 + s * 95, 248, 420 + s * 95, 180, "green", 6)
        d.text(420, 436, "给定接触模型与摩擦参数", 36, "muted")
    elif j == 4:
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
    elif j == 5:
        for i, name in enumerate(["原始轮廓", "新画面"]):
            x = 218 + 405 * i
            d.text(x, 67, name, 36, "ink", True)
            d.rect(x - 164, 129, 328, 257, "alt" if i == 0 else "soft", "line")
            d.line(x - 155, 312, x + 155, 312, "muted", 4)
            if i:
                cube(d, x + 76 * t, 260, "red", 51)
            d.rect(x - 51, 209, 102, 102, None, "green", 5)
        d.arrow(389, 258, 448, 258)
        d.text(420, 448, "对照物体边缘与原始标签", 36, "green")
    else:
        d.text(420, 51, "预测正确，动作仍可能过期", 39, "ink", True)
        d.arrow(75, 384, 786, 384, "ink")
        for x, y, s in [(304, 266, "计划合拢"), (657, 149, "延迟执行")]:
            d.line(x, y, x, 384, "muted", 3, True)
            d.text(x, 438, s, 34)
        d.line(94, 334, 775, 110, "accent", 5)
        d.rect(281, 243, 46, 46, "bg", "green", 4)
        hand(d, 304, 230 + 25 * t, 79 - t * 32)
        late = min(1, 1.5 * t)
        cube(d, 304 + 353 * late, 266 - 117 * late, "red", 23)


def timing(d, j, t):
    if j in (0, 1, 2):
        d.text(420, 49, "异步回放   ·   虚拟时钟（毫秒）", 38, "ink", True)
        d.line(88, 243, 755, 243, "muted", 3)
        for k in range(30, 71):
            x = 88 + 16.5 * (k - 30)
            d.line(x, 234, x, 252, "muted" if k % 10 == 0 else "line", 3)
            if k % 10 == 0:
                d.text(x, 285, str(k), 33, "ink")
        if j == 1:
            d.rect(253, 130, 396, 54, "line")
            d.rect(253, 130, 396 * min(1, 1.5 * t), 54, "orange")
            d.text(451, 100, "计算用时 24 ms", 36, "orange", True)
            d.line(649, 189, 649, 238, "orange", 4, True)
            d.line(583, 123, 583, 242, "red", 4, True)
            d.text(420, 380, "60 ms 时还要等 4 ms", 41, "red", True)
            d.text(420, 452, "只能选 30 ms 采样的结果", 34, "ink")
        else:
            d.text(597, 119, "释放 60    →    发送 61", 35, "accent", True)
            d.line(583, 158, 583, 243, "accent", 5)
            d.line(600, 158, 600, 243, "green", 5)
            d.dot(600, 243, 9, "green")
            if j == 2:
                if t >= 1 / 3:
                    d.arrow(88, 186, 599, 186, "orange", 6)
                    d.text(239, 139, "从采样开始", 32, "orange")
                    d.text(420, 382, "61 − 30 = 31 毫秒", 44, "red", True)
                else:
                    d.text(420, 382, "61 − 60 = 1 毫秒", 44, "green", True)
                if t >= 2 / 3:
                    d.text(420, 453, "超过 20 毫秒有效期", 36, "red")
            else:
                d.text(420, 379, "61 − 60 = 1 毫秒", 45, "green", True)
                d.text(420, 452, "为什么拒绝？" if t > 0.58 else "本轮时限 10 毫秒", 37, "ink")
    elif j in (3, 4):
        if j == 3:
            events = [
                ("5", "收到指令", "green"),
                ("25", "超时接管", "red"),
                ("27", "无控制权", "red"),
                ("30", "重新授权", "accent"),
                ("32", "执行新包", "green"),
            ]
        else:
            events = [
                ("10", "符号错误", "red"),
                ("12", "旧版通过", "green"),
                ("14", "重新授权", "accent"),
                ("15", "版本不符", "red"),
                ("16", "恢复执行", "green"),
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
        d.text(
            420, 446, "控制权由保护程序交还" if j == 3 else "启用 v1 后拒绝 v2 指令", 37, "muted"
        )
    elif j == 5:
        label(d, 420, 67, "固定输入")
        for i, (x, txt) in enumerate([(187, "FP16"), (653, "INT8")]):
            c = "accent" if not i else "violet"
            c = c if t >= i / 3 else "muted"
            d.arrow(420, 111, x, 174, c)
            label(d, x, 225, txt, c)
            d.text(x, 314, "半精度浮点" if not i else "八位整数量化", 34, c, True)
            d.arrow(x, 349, 420, 396, c if t >= 2 / 3 else "line")
        d.text(420, 443, "分别对照基准输出", 41, "ink", True)
    else:
        for i in range(100):
            x, y = 97 + i % 10 * 37, 70 + i // 10 * 37
            d.dot(x, y, 12, "red" if i < 20 and t >= 0.33 else "line")
        d.text(267, 462, "总数示意，非时序", 33, "muted")
        for y, txt, n, c in [(146, "发送超期", "0", "green"), (344, "选到旧指令", "20", "red")]:
            d.text(630, y - 49, txt, 34, "ink", True)
            d.text(630, y + 25, n if t > 0.33 or y == 146 else "?", 62, c, True)


def draw(d, n, j, t):
    {19: image_text, 20: actions, 21: clocks, 22: world, 23: timing}[n](d, j, t)
