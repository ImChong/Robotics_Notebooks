"""离线检查完整评审片。只需要 Python 标准库、FFmpeg 与 ffprobe。"""

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

from catalog import FPS, OUT, PREVIEW, read


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def stamp(t):
    h, m, s = t.split(":")
    return 3600 * int(h) + 60 * int(m) + float(s)


def validate_text(chapters):
    data = (PREVIEW / "fullstack.zh.vtt").read_text().strip().split("\n\n")
    require(data.pop(0) == "WEBVTT", "VTT 文件头异常")
    idx = 0
    prev = 0
    last = 0
    for n, c in enumerate(chapters, 1):
        z = read(n)
        require(
            c["n"] == n
            and c["name"] == f"{n:02}  {z['title']}"
            and c["level"] == z["level"]
            and c["module"] == z["module"],
            (n, "章节名称不符"),
        )
        require(c["start"] == last and c["end"] > last, (n, "章节时间不连续"))
        last = c["end"]
        require(
            1 <= len(z["refs"]) <= 5 and all(url.startswith("https://") for _, url, _ in z["refs"]),
            (n, "片尾资料布局或链接异常"),
        )
        demos = c["demos"]
        require(
            [q["title"] for q in demos] == [s["title"] for s in z["scenes"]], (n, "演示名称不符")
        )
        require(demos[0]["start"] == c["start"], (n, "首幕时间不符"))
        for j, demo in enumerate(demos):
            a = demo["start"] / FPS
            b = (demos[j + 1]["start"] if j + 1 < len(demos) else c["end"]) / FPS
            require(c["start"] / FPS <= a < b <= c["end"] / FPS, (n, j, "演示时间不连续"))
            for cue in z["scenes"][j]["lines"]:
                interval, line = data[idx].splitlines()
                start, end = map(stamp, interval.split(" --> "))
                require(
                    cue.partition("|")[0] == line and a <= start < end <= b and prev <= start,
                    (n, j, idx, line),
                )
                idx += 1
                prev = end
    require(idx == len(data), "多余字幕")
    print("逐句匹配", idx, "条，时间有序且没有跨章", flush=True)


def probe(path, *flags):
    return json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", *flags, "-of", "json", str(path)])
    )


def check_video(path, chapters, width):
    meta = probe(path, "-show_chapters", "-show_streams")
    streams = {s["codec_type"]: s for s in meta["streams"]}
    v, a = streams["video"], streams["audio"]
    require((v["width"], v["height"]) == (width, width * 9 // 16), v["width"])
    require(v["codec_name"] == "h264" and a["codec_name"] == "aac", path)
    expected = chapters[-1]["end"] / FPS
    for tag in [v, a]:
        require(abs(float(tag["duration"]) - expected) < 0.041, (path, tag["duration"], expected))
    for item, q in zip(meta["chapters"], chapters, strict=True):
        require(item["tags"]["title"] == q["name"], item)
        for k in ["start", "end"]:
            require(abs(float(item[k + "_time"]) - q[k] / FPS) < 0.001, item)
    packets = probe(path, "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags")[
        "packets"
    ]
    keys = [float(t["pts_time"]) for t in packets if "K" in t["flags"]]
    ticks = [round(float(t["pts_time"]) * FPS) for t in packets]
    require(
        ticks == sorted(set(ticks)) and ticks[0] == 0 and ticks[-1] + 1 == chapters[-1]["end"],
        "时间线不连续或结束帧缺失",
    )
    require(all(c["start"] / FPS in keys for c in chapters), "章节必须可以直接定位")
    gap = max(b - a for a, b in zip(keys, keys[1:] + [expected]))
    require(gap < 32, "最长关键帧间距异常")
    digest = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-f",
            "streamhash",
            "-hash",
            "sha256",
            "-",
        ]
    )
    print(
        path.name,
        width,
        expected,
        "秒",
        len(ticks),
        "帧，最大关键帧间隔",
        round(gap, 2),
        "秒",
        flush=True,
    )
    return digest, ticks


def decode(path):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "3",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )


def audio(path):
    r = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-map",
            "0:a",
            "-af",
            "ebur128=peak=true:framelog=verbose",
            "-f",
            "null",
            "-",
        ],
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    summary = r.stderr.split("Summary:")[-1]
    level = float(re.search(r"I:\s+(-?[0-9.]+) LUFS", summary)[1])
    peak = float(re.search(r"Peak:\s+(-?[0-9.]+) dBFS", summary)[1])
    require(-19 < level < -15 and peak <= -1, (level, peak))
    print(path.parent.name, "综合响度", level, "LUFS，真峰值", peak, "dBTP", flush=True)


def verify(folder, width, full):
    meta = json.loads((PREVIEW / "chapters.json").read_text())
    chapters = meta["chapters"]
    require(len(chapters) == 24 and meta["fps"] == FPS, "章节缺失")
    validate_text(chapters)
    files = [folder / f"fullstack-{k}.mp4" for k in ["light", "dark"]]
    tracks = [check_video(f, chapters, width) for f in files]
    require(tracks[0] == tracks[1], "两版音频或绘制时刻不一致")
    if full:
        with ThreadPoolExecutor(3) as threads:
            tasks = [threads.submit(decode, p) for p in files] + [threads.submit(audio, files[0])]
            for job in tasks:
                job.result()
    print("通过", folder.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master", action="store_true")
    p.add_argument("--decode", action="store_true")
    opt = p.parse_args()
    verify(OUT if opt.master else PREVIEW, 1920 if opt.master else 1600, opt.decode)
