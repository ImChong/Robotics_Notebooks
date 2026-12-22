"""一次剪辑生成两个主题共用的声音、章节、意群时间码及文献索引。"""

import json
import subprocess
import sys
from functools import lru_cache

from catalog import CACHE, FPS, OUT, PILOT, PREVIEW, SR, narration, read, save

sys.path.insert(0, str(PILOT))
import verify as sample  # noqa: E402


@lru_cache(None)
def lip():
    return sample.preview_timeline()[:-1]  # 片尾文献在全片最后统一呈现


def block(n):
    """片内时间以整数帧保存，语音起止保留毫秒。"""
    doc = read(n)
    items = []
    if n == 9:
        for j, s in enumerate(lip()):
            items.append(
                dict(
                    index=j,
                    start=round(s["start"] * FPS),
                    end=round(s["end"] * FPS),
                    cues=s["cues"],
                )
            )
        return items
    cursor = 0
    for j, scene in enumerate(doc["scenes"]):
        path, _ = narration(n, j, scene)
        m = json.loads(path.with_suffix(".json").read_text())
        assert len(m["cues"]) == len(scene["lines"])
        cues = []
        for q, line in zip(m["cues"], scene["lines"]):
            cues.append(
                dict(
                    start=round(cursor / FPS + q["start"], 3),
                    end=round(cursor / FPS + q["end"], 3),
                    text=line.split("|")[0],
                )
            )
        items.append(dict(index=j, start=cursor, end=cursor + m["frames"], cues=cues))
        cursor += m["frames"]
    if n == 24:
        # 每页并列两章的资料。最后一页保留 L12 和综合项目。
        for i in range(12):
            items.append(
                dict(index=len(items), start=cursor, end=cursor + 10 * FPS, cues=[], refs=i)
            )
            cursor += 10 * FPS
    return items


def stamp(sec):
    minutes, ms = divmod(round(sec * 1000), 60000)
    hour, m = divmod(minutes, 60)
    return f"{hour:02}:{m:02}:{ms // 1000:02}.{ms % 1000:03}"


def assemble():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    PREVIEW.mkdir(exist_ok=True)
    pos = 0
    meta = [";FFMETADATA1", "title=运动控制 → 物理智能全栈成长路线", "artist=Robotics Notebooks"]
    subs = ["WEBVTT", ""]
    chapters = []
    docs = [
        "# 逐章资料与复算入口",
        "",
        "章节时间为视频内时间。取放故障与步行回放来自仓库样例，模型示意和论文实验在各章分别标注。",
        "",
    ]
    with (CACHE / "track.pcm").open("wb") as track:
        for n in range(1, 25):
            part = block(n)
            data = read(n)
            name = f"{n:02}  {data['level']}  {data['title']}"
            docs.extend([f"## {stamp(pos / FPS)[:8]} · {name}", ""])
            for ref, url, topic in data["refs"]:
                docs.append(f"- [{ref}]({url}) · {topic}")
            docs.append("")
            if n == 9:
                pcm = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(sample.VIDEO),
                        "-map",
                        "0:a:0",
                        "-t",
                        str(part[-1]["end"] / FPS),
                        "-ac",
                        "1",
                        "-ar",
                        str(SR),
                        "-f",
                        "s16le",
                        "-",
                    ]
                )
                track.write(pcm)
            for i in part:
                if n != 9:
                    if "refs" in i:
                        track.write(bytes((i["end"] - i["start"]) * SR // FPS * 2))
                    else:
                        j = i["index"]
                        track.write(
                            narration(n, j, data["scenes"][j])[0].with_suffix(".pcm").read_bytes()
                        )
                for q in i["cues"]:
                    subs.extend(
                        [
                            f"{stamp(pos / FPS + q['start'])} --> {stamp(pos / FPS + q['end'])}",
                            q["text"],
                            "",
                        ]
                    )
            end = pos + part[-1]["end"]
            assert track.tell() == end * (SR // FPS) * 2, (n, end, track.tell())
            chapters.append(dict(n=n, name=name, start=pos, end=end))
            meta.extend(
                ["[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={pos}", f"END={end}", f"title={name}"]
            )
            print(n, stamp(pos / FPS), name)
            pos = end
    (CACHE / "markers.txt").write_text("\n".join(meta) + "\n")
    save(PREVIEW / "chapters.json", {"fps": FPS, "chapters": chapters})
    (PREVIEW / "fullstack.zh.vtt").write_text("\n".join(subs))
    (PREVIEW / "SOURCES.md").write_text("\n".join(docs))
    # AAC 有损编码后峰值可能升高。先在四倍采样率下限制瞬态，保留编码余量。
    limiter = f"volume=-1dB,aresample={4 * SR},alimiter=limit=0.52:attack=5:release=50:level=false:latency=true,aresample={SR}"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-i",
            str(CACHE / "track.pcm"),
            "-af",
            limiter,
            "-c:a",
            "aac",
            "-b:a",
            "84k",
            str(CACHE / "voice.m4a"),
        ],
        check=True,
    )
    print("总长", stamp(pos / FPS))


if __name__ == "__main__":
    assemble()
