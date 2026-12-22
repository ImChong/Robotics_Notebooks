"""摄制 1920 × 1080 网页双主题版。通过 1/25 秒时基为每个变化分配画面。"""

import argparse
import importlib
from functools import lru_cache

import cairo
from board import Board
from catalog import CACHE, FPS, STAGES, read, stage
from cut import block

W, H = 1920, 1080


def head(d, n, data):
    # 复用网页 site-brand-mark 的轮廓和两段折线。
    x, y = 79, 23

    def pt(a, b):
        return x + 1.65 * a, y + 1.65 * b

    d.poly(
        [
            pt(a, b)
            for a, b in [
                (4.5, 9.5),
                (12, 6.5),
                (20, 9.5),
                (27.5, 6.5),
                (27.5, 22.5),
                (20, 25.5),
                (12, 22.5),
                (4.5, 25.5),
                (4.5, 9.5),
            ]
        ],
        stroke="ink",
        width=3.5,
    )
    for k, h in [(12, 6.5), (20, 9.5)]:
        d.line(*pt(k, h), *pt(k, h + 16), "line", 2.5)
    points = [pt(8.5, 19.5), pt(16, 14.5), pt(23.5, 12)]
    d.poly(points, stroke="accent", width=4)
    for a, b in points:
        d.dot(a, b, 3.4, "accent")
    d.text(149, 52, "Robotics Notebooks", 37, "ink", True, "left")
    d.line(529, 31, 529, 73, "line", 2)
    d.text(557, 52, "全栈成长主路线", 33, "ink", True, "left")
    d.text(1832, 51, f"{n:02} / 24", 35, "muted", False, "right", mono=True)
    for k in range(24):
        d.rect(1110 + k * 22, 47, 16, 9, "accent" if k < n else "line")
    d.line(0, 103, 1920, 103, "line", 2)


def card(d, n, doc, scene, j, t):
    # 让听众一直看得到整件事进行到哪一步。
    current = stage(n)
    for index, label in enumerate(STAGES):
        x = 80 + index * 298
        col = "accent" if index == current else "muted"
        if index == current:
            d.rect(x, 124, 258, 69, "soft")
        d.text(x + 129, 157, label, 37, col, index == current)
        if index + 1 < len(STAGES):
            d.arrow(x + 267, 157, x + 290, 157, "line", 4)
    d.text(83, 252, scene["title"], 71, "ink", True, "left", 1554)
    d.text(
        1832, 255, f"{j + 1:02} / {len(doc['scenes']):02}", 32, "muted", False, "right", mono=True
    )
    d.rect(82, 332, 842, 512, "bg", "line", 2)
    d.c.save()
    d.c.translate(83, 333)
    d.c.rectangle(0, 0, 840, 510)
    d.c.clip()
    name = (
        "main"
        if n in [1, 2, 3, 9, 24]
        else "control"
        if n < 13
        else "learning"
        if n < 19
        else "future"
    )
    importlib.import_module("visual_" + name).draw(d, n, j, t)
    d.c.restore()
    for i, (label, explain) in enumerate(scene["rows"]):
        step = min(2, int(t * 3))
        active = step == i
        y = 332 + i * 168
        if active:
            d.rect(973, y, 863, 162, "soft")
            d.rect(973, y, 6, 162, "accent")
        elif i == 0 or i == 1:
            d.line(987, y + 165, 1828, y + 165, "line", 2)
        d.dot(1020, y + 46, 8, "accent" if active else "muted")
        d.text(1053, y + 45, label, 37, "accent" if active else "muted", True, "left", 735)
        if i > step:
            continue
        d.text(1047, y + 109, explain, 48, "ink", active, "left", 759)
    if t >= 0.53:
        d.text(83, 913, scene["key"], 46, "accent", True, "left", 1675)


def caption(d, text):
    d.line(0, 959, W, 959, "line", 2)
    d.rect(0, 961, W, 120, "bg")
    if text:
        d.text(960, 1016, text, 56, "ink", True, "center", 1784)


def references(d, i):
    d.text(85, 184, "一手资料与复算入口", 60, "ink", True, "left")
    d.text(1824, 180, f"{i + 1:02} / 12", 36, "accent", True, "right", mono=True)
    for side in (0, 1):
        n = 2 * i + 1 + side
        x = 84 + side * 892
        z = document(n)
        d.text(x, 298, f"{n:02}   {z['title']}", 39, "accent", True, "left", 830)
        for j, (name, link, scope) in enumerate(z["refs"]):
            y = 352 + j * 117
            d.line(x, y, x + 837, y, "line", 2)
            d.text(x + 5, y + 38, name, 37, "ink", True, "left", 827)
            d.text(x + 5, y + 84, scope, 33, "muted", False, "left", 827)
    d.line(0, 958, W, 958, "line", 2)
    d.text(960, 1015, "逐章链接见随片资料  /  SOURCES.md", 42, "muted")


document = lru_cache(None)(read)


def progress(item, seconds):
    cues = item["cues"]
    for i, q in enumerate(cues):
        end = cues[i + 1]["start"] if i + 1 < len(cues) else q["end"]
        if seconds < end:
            return (i + max(0, (seconds - q["start"]) / (end - q["start"]))) / len(cues)
    return 1.0


def paint(surf, theme, n, item, frame):
    doc = document(n)
    j = item["index"]
    d = Board(cairo.Context(surf), theme)
    d.rect(0, 0, W, H, "page")
    head(d, n, doc)
    secs = frame / FPS
    if "refs" in item:
        references(d, item["refs"])
        return
    card(d, n, doc, doc["scenes"][j], j, progress(item, secs))
    caption(d, next((q["text"] for q in item["cues"] if q["start"] <= secs < q["end"]), ""))
    surf.flush()


def proof(theme, numbers):
    from PIL import Image

    out = CACHE / "proof" / theme
    out.mkdir(parents=True, exist_ok=True)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    for n in numbers:
        for item in block(n):
            i = item["index"]
            frame = round((item["cues"][-1]["end"] - 0.4) * FPS) if item["cues"] else item["start"]
            paint(surf, theme, n, item, frame)
            im = Image.frombytes("RGB", (W, H), bytes(surf.get_data()), "raw", "BGRX")
            im.resize((960, 540), Image.LANCZOS).save(out / f"{n:02}-{i:02}.jpg", quality=93)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("chapters", nargs="*", type=int)
    args = p.parse_args()
    for theme in ("light", "dark"):
        proof(theme, args.chapters or range(1, 25))
