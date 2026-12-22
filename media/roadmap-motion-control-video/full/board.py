"""网页 Tech 主题令牌、机器人透明图层和共用矢量绘图接口。"""

import ctypes
import importlib
import json
import math
import re
from functools import lru_cache

import cairo
from catalog import CACHE, PILOT, ROOT, read

DOCS = ROOT.parents[2] / "docs"


@lru_cache(None)
def palette(mode):
    css = (DOCS / "style.css").read_text()
    selector = '[data-theme="light"]' if mode == "light" else ":root"
    text = css.split(selector + " {", 1)[1].split("}", 1)[0]
    raw = dict(re.findall(r"--([\w-]+):\s*(#[A-Fa-f0-9]{6});", text))
    mapping = {
        "page": "bg",
        "bg": "surface",
        "ink": "ink",
        "muted": "ink-muted",
        "alt": "bg-alt",
        "accent": "accent",
        "on": "on-accent",
        "green": "co-route-1",
        "orange": "co-route-2",
        "violet": "co-route-3",
        "red": "co-route-4",
        "cyan": "co-route-5",
    }
    p = {name: raw[val][1:] for name, val in mapping.items()}
    for key, factor in [("line", 0.17), ("soft", 0.105)]:
        a, b = rgb(p["bg"]), rgb(p["ink" if key == "line" else "accent"])
        p[key] = "".join(
            f"{round(255 * (x * (1 - factor) + y * factor)):02x}" for x, y in zip(a, b)
        )
    return p


@lru_cache(None)
def rgb(s):
    return tuple(int(s[i : i + 2], 16) / 255 for i in (0, 2, 4))


@lru_cache(None)
def register():
    from fontTools.ttLib import TTFont

    lib = ctypes.CDLL("libfontconfig.so.1")
    lib.FcConfigAppFontAddFile.argtypes = (ctypes.c_void_p, ctypes.c_char_p)
    CACHE.mkdir(exist_ok=True)
    for name in ["geist", "geist-mono"]:
        f = DOCS / f"fonts/{name}-latin-wght-normal.woff2"
        t = CACHE / f"{name}.ttf"
        if not t.exists():
            face = TTFont(f)
            face.flavor = None
            face.save(t)
        if not lib.FcConfigAppFontAddFile(None, str(t).encode()):
            raise ValueError(t)


@lru_cache(24)
def image(path):
    return cairo.ImageSurface.create_from_png(str(path))


@lru_cache(1)
def dots():
    return json.loads((CACHE / "piper/points.json").read_text())


@lru_cache(4096)
def split(text, mono):
    out = []
    for ch in text:
        code = ord(ch)
        if code < 127:
            family = "Geist Mono" if mono else "Geist"
        elif (
            0x370 <= code <= 0x3FF
            or 0x1D00 <= code <= 0x1DFF
            or 0x2000 <= code <= 0x2AFF
            or ch in "²³¹°·±×÷"
        ):
            family = "DejaVu Sans"
        else:
            family = "Noto Sans CJK SC"
        if out and out[-1][0] == family:
            out[-1][1] += ch
        else:
            out.append([family, ch])
    return out


class Board:
    def __init__(self, ctx, mode):
        register()
        self.c = ctx
        self.mode = mode
        self.p = palette(mode)
        self.check = False
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)

    def ink(self, col):
        self.c.set_source_rgb(*rgb(self.p[col]))

    def text(
        self, x, y, s, size=34, color="ink", bold=False, align="center", limit=None, mono=False
    ):
        s = str(s)
        c = self.c

        def setfont(f):
            c.select_font_face(f, cairo.FONT_SLANT_NORMAL, int(bold))
            c.set_font_size(size)

        runs = split(s, mono)
        for _ in range(4):
            widths = []
            for f, v in runs:
                setfont(f)
                widths.append(c.text_extents(v).x_advance)
            w = sum(widths)
            if not limit or w <= limit + 1:
                break
            size *= 0.98 * limit / w
        x -= w * {"center": 0.5, "left": 0, "right": 1}[align]
        self.ink(color)
        if self.check and (x < 0 or x + w > 840 or y - size * 0.5 < 0 or y + size * 0.5 > 510):
            print("边界", self.check, round(x), round(y), s, round(w))
        for (f, v), advance in zip(runs, widths):
            setfont(f)
            c.move_to(x, y + size * (0.347 if f == "Noto Sans CJK SC" else 0.35))
            c.show_text(v)
            x += advance
        c.new_path()

    def paint(self, fill, stroke, width):
        c = self.c
        if fill:
            self.ink(fill)
            c.fill_preserve()
        if stroke:
            self.ink(stroke)
            c.set_line_width(width)
            c.stroke()
        c.new_path()

    def rect(self, x, y, w, h, fill="soft", stroke=None, width=2):
        self.c.rectangle(x, y, w, h)
        self.paint(fill, stroke, width)

    def dot(self, x, y, r, fill="accent", stroke=None, width=3):
        self.c.new_path()
        self.c.arc(x, y, r, 0, math.tau)
        self.paint(fill, stroke, width)

    def poly(self, points, fill=None, stroke="ink", width=4):
        self.c.new_path()
        for x, y in points:
            self.c.line_to(x, y)
        if fill:
            self.c.close_path()
        self.paint(fill, stroke, width)

    def line(self, x1, y1, x2, y2, color="ink", width=4, dash=False):
        if dash:
            self.c.set_dash([10, 10])
        self.poly([(x1, y1), (x2, y2)], None, color, width)
        self.c.set_dash([])

    def arrow(self, x1, y1, x2, y2, color="accent", width=5):
        r = math.hypot(x2 - x1, y2 - y1)
        if r < 1:
            return
        a, b = (x2 - x1) / r, (y2 - y1) / r
        h = min(0.66 * r, 3.6 * width)
        u, v = x2 - h * a, y2 - h * b
        self.line(x1, y1, u, v, color, width)
        self.poly(
            [(x2, y2), (u + b * h * 0.52, v - a * h * 0.52), (u - b * h * 0.52, v + a * h * 0.52)],
            color,
            None,
        )

    def robot(self, kind, frame, x, y, w, h):
        c = self.c
        piper = kind == "piper"
        k = round(max(0, min(72 if piper else 119, frame)))
        pic = image(CACHE / f"piper/{k:03}.png" if piper else PILOT / f"g1/cache/{kind}/{k:04}.png")
        r = min(w, h)
        u, v = x + (w - r) / 2, y + (h - r) / 2
        c.save()
        c.translate(u, v)
        c.scale(r / 900, r / 900)
        c.set_source_surface(pic)
        c.paint()
        c.restore()
        if piper:
            q, z = dots()[k]
            self.dot(u + q * r, v + z * r, 9, "red", "bg", 3)


def test(module, numbers):
    from PIL import Image

    m = importlib.import_module(module)
    keys = [(n, j) for n in numbers for j, s in enumerate(read(n)["scenes"])]
    out = Image.new("RGB", (1280, math.ceil(len(keys) / 4) * 196), "#546476")
    for i, (n, j) in enumerate(keys):
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, 840, 510)
        d = Board(cairo.Context(surf), "dark" if i % 2 else "light")
        d.check = (n, j)
        for t in (0.05, 0.45, 0.97):
            d.rect(0, 0, 840, 510, "bg")
            m.draw(d, n, j, t)
        im = Image.frombytes("RGB", (840, 510), bytes(surf.get_data()), "raw", "BGRX")
        out.paste(im.resize((316, 192)), (i % 4 * 320, i // 4 * 196))
    out.save(CACHE / f"{module}.jpg", quality=94)
