"""将足底球与地面的几何接触点、凸包投影叠到 Blender 透明图层。"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent / "cache"
CYAN = (46, 230, 203)


def hull(points):
    def half(seq):
        result = []
        for p in seq:
            while len(result) >= 2:
                a, b = result[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0]):
                    break
                result.pop()
            result.append(p)
        return result[:-1]

    pts = sorted(map(tuple, points))
    return half(pts) + half(reversed(pts))


def project(shot, number):
    base = OUT / "raw" / shot / f"{number:04}"
    robot = Image.open(base.with_suffix(".png")).convert("RGBA")
    data = json.loads(base.with_suffix(".json").read_text())
    points = [p for foot in data if abs(foot["gap"]) < 1e-6 for p in foot["points"]]
    if len(points) != (4 if number < 72 else 8):
        raise ValueError(f"第 {number} 帧接触点数有误")
    detail = shot != "hero"
    shadow = Image.new("RGBA", robot.size)
    ink = ImageDraw.Draw(shadow)
    for foot in data:
        ink.polygon(hull(foot["points"]), fill=(0, 5, 12, 173 if abs(foot["gap"]) < 1e-6 else 76))
    shadow = shadow.filter(ImageFilter.GaussianBlur(17 if detail else 5))
    shadow.alpha_composite(robot)
    # 正交相机的平面投影保持凸包。使用三倍抗锯齿绘图，留出光晕宽度。
    scale = 3
    left = int(min(p[0] for p in points)) - 34
    top = int(min(p[1] for p in points)) - 34
    w = int(max(p[0] for p in points)) - left + 35
    h = int(max(p[1] for p in points)) - top + 35
    pts = [(round((x - left) * scale), round((y - top) * scale)) for x, y in points]
    polygon = hull(pts)
    layer = Image.new("RGBA", (w * scale, h * scale))
    draw = ImageDraw.Draw(layer)
    draw.polygon(polygon, fill=(*CYAN, 53 if detail else 80))
    draw.line(polygon + [polygon[0]], fill=(*CYAN, 255), width=(4 if detail else 2) * scale)
    for x, y in pts:
        for radius, color in [
            (12 if detail else 3.6, (3, 35, 40)),
            (9 if detail else 2.6, CYAN),
            (4.5 if detail else 1, (231, 255, 248)),
        ]:
            r = round(radius * scale)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    layer = layer.resize((w, h), getattr(Image, "Resampling", Image).LANCZOS)
    glow = Image.new("RGBA", (w, h), CYAN)
    glow.putalpha(layer.getchannel("A").filter(ImageFilter.GaussianBlur(8 if detail else 4)))
    shadow.alpha_composite(glow, (left, top))
    shadow.alpha_composite(layer, (left, top))
    out = OUT / "top.png" if shot == "top" else OUT / shot / base.with_suffix(".png").name
    out.parent.mkdir(exist_ok=True)
    shadow.save(out, compress_level=2)


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or range(120):
        project("hero", i)
        project("feet", i)
        if i == 119:
            project("top", i)
