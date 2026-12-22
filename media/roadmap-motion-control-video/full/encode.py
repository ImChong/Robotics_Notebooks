"""将每章编码为 H.264 可变帧率视频。只在源画面改变时存帧，成片按 PTS 精确拼接。"""

import argparse
import subprocess
from fractions import Fraction

import av
import cairo
import numpy as np
from av.video.frame import PictureType
from catalog import CACHE, FPS, OUT
from cut import block
from film import H, W, paint

TIME_BASE = Fraction(1, FPS)


# 章节和必要的长镜头强制 IDR；图示按变化程度选取更新间距。
def moments(n, item):
    a, b = item["start"], item["end"]
    j = item["index"]
    grid = {a}
    for q in item["cues"]:
        grid.update((round(q["start"] * FPS + 0.4999), round(q["end"] * FPS + 0.4999)))
    if "refs" not in item:
        if n == 9:
            step = 2 if j in (0, 2, 3, 4, 7, 9, 12, 13, 16, 17) else 4
        elif (n, j) in ((1, 0), (3, 0), (5, 1), (16, 0), (16, 1), (16, 2)):
            step = 5
        elif n in (4, 5, 7, 8, 10, 11, 16, 19, 20, 24) or (n == 1 and j in (1, 2, 5)):
            step = 10
        else:
            step = 18
        grid.update(range(a, b, step))
    return sorted(f for f in grid if a <= f < b)


def video(theme, n, crf=24):
    folder = CACHE / theme
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / f"{n:02}.mp4"
    profile = block(n)
    end = profile[-1]["end"]
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    count = 0
    last = None
    key = -99999
    tmp = dest.with_suffix(".part.mp4")
    with av.open(str(tmp), "w", options={"video_track_timescale": "12800"}) as mux:
        stream = mux.add_stream("libx264", rate=FPS)
        stream.width, stream.height = W, H
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = TIME_BASE
        stream.codec_context.thread_count = 4
        stream.codec_context.max_b_frames = 0
        stream.options = {
            "crf": str(crf),
            "preset": "veryfast",
            "x264-params": "keyint=400:scenecut=0:ref=3:aq-mode=1:aq-strength=0.8",
        }
        for item in profile:
            changes = moments(n, item)
            if item["end"] == end and end - 1 not in changes:
                changes.append(end - 1)
            for index in changes:
                paint(surf, theme, n, item, index)
                pixels = surf.get_data()
                ident = hash(pixels.toreadonly().tobytes())
                iskey = index - key >= FPS * 11
                if ident == last and not iskey and index != end - 1:
                    continue
                last = ident
                a = np.frombuffer(pixels, np.uint8).reshape(H, W, 4)
                f = av.VideoFrame.from_ndarray(a, format="bgra").reformat(format="yuv420p")
                f.pts = index
                f.time_base = TIME_BASE
                if iskey:
                    f.pict_type = PictureType.I
                    key = index
                for packet in stream.encode(f):
                    mux.mux(packet)
                count += 1
        for packet in stream.encode():
            mux.mux(packet)
    with av.open(str(tmp)) as check:
        track = check.streams.video[0]
        if abs(float(track.duration * track.time_base) - end / FPS) > 0.002:
            raise ValueError((n, track.duration * track.time_base, end / FPS))
    tmp.replace(dest)
    print(
        theme,
        n,
        "秒",
        end / FPS,
        "帧",
        count,
        "MiB",
        round(dest.stat().st_size / 1048576, 3),
        flush=True,
    )


def join(theme):
    listing = CACHE / f"{theme}.txt"
    listing.write_text("".join(f"file '{theme}/{n:02}.mp4'\n" for n in range(1, 25)))
    dest = OUT / f"fullstack-{theme}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-i",
            str(CACHE / "voice.m4a"),
            "-f",
            "ffmetadata",
            "-i",
            str(CACHE / "markers.txt"),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map_metadata",
            "2",
            "-map_chapters",
            "2",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )
    print(dest, round(dest.stat().st_size / 1048576, 2), "MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("theme", choices=["light", "dark"])
    parser.add_argument("chapters", nargs="*", type=int)
    parser.add_argument("--crf", type=int, default=24)
    parser.add_argument("--join", action="store_true")
    args = parser.parse_args()
    if args.join:
        join(args.theme)
    else:
        for i in args.chapters or range(1, 25):
            video(args.theme, i, args.crf)
