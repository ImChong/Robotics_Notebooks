"""离线检查 L4.1 发布文件。运行 python3 verify.py，需要 ffprobe 和 ffmpeg。"""

import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path

from story import scenes

PREVIEW = Path(__file__).resolve().parent / "preview"
VIDEO = PREVIEW / "l41.mp4"
CAPTIONS = PREVIEW / "l41.zh.vtt"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def probe(*args):
    return json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-of", "json", *args, VIDEO])
    )


def check_movie(info, packets):
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio = next(s for s in info["streams"] if s["codec_type"] == "audio")
    require((video["codec_name"], audio["codec_name"]) == ("h264", "aac"), "编码须为 H.264 / AAC")
    require((video["width"], video["height"]) == (1920, 1080), "分辨率须为 1920 × 1080")
    require(Fraction(video["avg_frame_rate"]) == 25, "视频须为 25 fps")
    duration = float(video["duration"])
    drift = abs(float(audio["duration"]) - duration)
    require(240 <= duration <= 300, f"片长 {duration:.3f} 秒，超过 4–5 分钟范围")
    require(drift <= 0.100001, f"音视频长度差 {drift:.3f} 秒，超过 0.1 秒")

    keys = sorted(float(p["pts_time"]) for p in packets if "K" in p["flags"])
    require(keys and keys[0] == 0, "第一帧应为从零秒开始的关键帧")
    gap = max(b - a for a, b in zip(keys, keys[1:] + [duration]))
    require(gap <= 2.050001, f"最长关键帧间隔 {gap:.3f} 秒，超过 2.05 秒")

    chapters = info["chapters"]
    require(len(chapters) == len(scenes), f"预期 {len(scenes)} 章，实际 {len(chapters)} 章")
    previous = 0
    for i, (chapter, (_, expected, _)) in enumerate(zip(chapters, scenes), 1):
        title = chapter.get("tags", {}).get("title", "").strip()
        title = re.sub(rf"^0*{i}[.、 ]+\s*", "", title)
        require(title == expected, f"第 {i} 章标题应为「{expected}」，实际为「{title}」")
        start, end = float(chapter["start_time"]), float(chapter["end_time"])
        require(previous <= start < end <= duration + 0.001, f"第 {i} 章时间重叠或越界")
        previous = end
    print(f"H.264 / AAC · 1920×1080 · 25 fps · {duration:.2f} 秒 · {len(chapters)} 章")
    print(f"音视频长度差 {drift:.3f} 秒 · 最长关键帧间隔 {gap:.3f} 秒")
    return duration


def seconds(stamp):
    match = re.fullmatch(r"(?:(\d{2,}):)?([0-5]\d):([0-5]\d\.\d{3})", stamp)
    require(match, f"WebVTT 时间戳无效 {stamp!r}")
    h, m, s = match.groups("0")
    return round(3600 * int(h) + 60 * int(m) + float(s), 3)


def check_subtitles(text, duration):
    expected = [
        line.partition("|")[0]
        for _, _, script in scenes
        for line in script.splitlines()
        if line.strip()
    ]
    header, *blocks = re.split(r"\n[ \t]*\n+", text.strip())
    require(header == "WEBVTT", "缺少 WEBVTT 文件头或头部空行")
    require(len(blocks) == len(expected), f"预期 {len(expected)} 条字幕，实际 {len(blocks)} 条")
    previous = 0
    cues = []
    for i, (block, line) in enumerate(zip(blocks, expected), 1):
        rows = block.splitlines()
        if rows[0].isdigit():
            rows.pop(0)
        require(len(rows) >= 2 and " --> " in rows[0], f"第 {i} 条字幕格式有误")
        start, end = map(seconds, rows[0].split(" --> "))
        require(previous <= start < end <= duration + 0.001, f"第 {i} 条字幕时间重叠或越界")
        previous = end
        actual = "".join(rows[1:])
        punctuation = "，。？！；：、…,.?!;: "
        require(
            actual.rstrip(punctuation) == line.rstrip(punctuation),
            f"第 {i} 条字幕应为「{line}」，实际为「{actual}」",
        )
        cues.append(dict(start=start, end=end, text=actual))
    print(f"{len(blocks)} 条字幕逐句匹配，时间顺序正确")
    return cues


def preview_timeline():
    """从评审版的章节与 VTT 恢复时间线，方便不改旁白的离线重绘。"""
    chapters = probe("-show_chapters")["chapters"]
    cues = check_subtitles(
        CAPTIONS.read_text(encoding="utf-8-sig"), float(chapters[-1]["end_time"])
    )
    plan = []
    for chapter, (name, title, script) in zip(chapters, scenes, strict=True):
        start, end = float(chapter["start_time"]), float(chapter["end_time"])
        items = [q for q in cues if start <= q["start"] < q["end"] <= end]
        require(chapter["tags"]["title"] == title, f"{name} 章节标题有变化")
        require(len(items) == len(script.strip().splitlines()), f"{name} 字幕跨越章节")
        plan.append(dict(name=name, title=title, start=start, end=end, cues=items))
    return plan


def check_audio(path):
    # 单遍测量解码后的 AAC，只读 loudnorm 的输入指标。
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-xerror",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-af",
            "loudnorm=I=-17:TP=-1:print_format=json",
            "-f",
            "null",
            "-",
        ],
        check=True,
        stderr=subprocess.PIPE,
        text=True,
    )
    report = json.loads(result.stderr[result.stderr.rfind("{") : result.stderr.rfind("}") + 1])
    loudness, peak = float(report["input_i"]), float(report["input_tp"])
    require(abs(loudness + 17) <= 1.5, f"综合响度 {loudness} LUFS，目标 −17 ± 1.5 LUFS")
    require(peak <= -1, f"真峰值 {peak} dBTP，超过 −1 dBTP")
    print(f"综合响度 {loudness:.2f} LUFS · 真峰值 {peak:.2f} dBTP")


def main():
    for path in [VIDEO, CAPTIONS]:
        require(path.is_file(), f"找不到 {path}")
    info = probe("-show_streams", "-show_chapters")
    packets = probe("-select_streams", "v:0", "-show_entries", "packet=pts_time,flags")["packets"]
    check_movie(info, packets)
    preview_timeline()
    check_audio(VIDEO)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"{exc.cmd[0]} 失败 {exc.stderr or exc}") from exc
    except (ValueError, OSError, KeyError, StopIteration, ZeroDivisionError) as exc:
        raise SystemExit(f"验收失败，{exc or '缺少音频或视频轨道'}") from exc
