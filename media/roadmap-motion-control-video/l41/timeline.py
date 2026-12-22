"""本地对齐各幕旁白。缺少 WAV 时仅预对齐，全部到齐后生成混音、字幕与章节。"""

import argparse
import hashlib
import json
import subprocess
import wave
from functools import lru_cache

import numpy as np
from story import scenes
from voice import ROOT, audio_path, lines, promo

CACHE, PREVIEW = ROOT / "cache", ROOT / "preview"
FPS, SR = 25, promo.SR
FRAME = SR // FPS
PCM = ["-f", "f32le", "-ar", str(SR), "-ac", "1"]
LEAD, TAIL = round(0.25 * SR), round(0.45 * SR)
PROMPT = "中文简体，机器人，质心，零力矩点，支撑区间，捕获点，毫米。"


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        "small", device="cpu", compute_type="int8", cpu_threads=6, local_files_only=True
    )


class Narrator:
    def transcribe(self, wav, **options):
        # 小模型在整稿提示下有时只识别最后一句。仅提示术语，保留独立听写结果。
        options.update(initial_prompt=PROMPT, temperature=0)
        return _model().transcribe(wav, **options)


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def align(name, script, path):
    from align_whisper import align_scene

    spoken = [speech for _, speech in lines(script)]
    # 只改显示文字时复用识别。重录、改读法或重新断句均单独缓存。
    key = hashlib.sha256(path.read_bytes())
    key.update((PROMPT + "\n" + "\n".join(spoken)).encode())
    cached = CACHE / f"asr-{name}-{key.hexdigest()[:16]}.json"
    if not cached.exists():
        data = align_scene(
            Narrator(),
            dict(
                id=name,
                wav_path=str(path),
                speech_start=0,
                scene_start=0,
                clauses=[dict(display=s) for s in spoken],
            ),
        )
        if len(data["subtitles"]) != len(spoken) or not data["words_count"]:
            raise ValueError(f"{name} 未识别或字幕条数不符，请核对音频")
        _save(cached, data)
    data = json.loads(cached.read_text(encoding="utf-8"))
    print(
        f"{name} {data['wav_duration']:.2f}s  匹配 {data['match_ratio']:.1%}  {cached.name}",
        flush=True,
    )
    if data["match_ratio"] < 0.8:
        print("请核听", data["recognized_text"], flush=True)
    return data["subtitles"]


def ffmpeg(source, filters="anull"):
    """用单声道浮点 PCM 保留重采样时超过满量程的瞬态供限幅处理。"""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if isinstance(source, np.ndarray):
        cmd += [*PCM, "-i", "pipe:0"]
        raw = source.tobytes()
    else:
        cmd += ["-i", str(source)]
        raw = None
    audio = subprocess.check_output(cmd + ["-af", filters, *PCM, "pipe:1"], input=raw)
    return np.frombuffer(audio, dtype="<f4")


def measure(audio):
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        *PCM,
        "-i",
        "pipe:0",
        "-af",
        "loudnorm=print_format=json",
        "-f",
        "null",
        "-",
    ]
    log = subprocess.run(cmd, input=audio.tobytes(), capture_output=True, check=True).stderr
    report = json.loads(log[log.rindex(b"{") : log.rindex(b"}") + 1])
    return float(report["input_i"]), float(report["input_tp"])


def normalize(audio, tempo):
    if tempo != 1:
        audio = ffmpeg(audio, f"atempo={tempo}")
    level, peak = measure(audio)
    if not np.isfinite(level):
        raise ValueError("没有可测的旁白")
    gain = -17 - level
    # 只对需要限幅的幕启用四倍过采样，补偿前瞻延迟以保留词级时间戳。
    if peak + gain > -3:
        audio = ffmpeg(
            audio,
            f"volume={gain}dB,aresample=192000,"
            "alimiter=limit=0.7:attack=5:release=50:level=false:latency=true",
        )
        level, peak = measure(audio)
        gain = min(-17 - level, -2.2 - peak)
    return audio * 10 ** (gain / 20)


def prepare(script, path, aligned, offset, tempo):
    audio = ffmpeg(path)
    # 每 10 ms 量一次有效值。原录音自带静音，去掉多余部分，再统一补幕间留白。
    hop = SR // 100
    blocks = audio[: len(audio) // hop * hop].reshape(-1, hop)
    active = np.flatnonzero(np.mean(blocks**2, axis=1) > 0.003**2)
    if not len(active):
        raise ValueError(f"{path.name} 未检测到声音")
    trim = max(0, int(active[0]) - 5) * hop
    stop = (int(active[-1]) + 10) * hop
    audio = normalize(audio[trim:stop], tempo)
    gaps = [((a + 1) / 100, b / 100) for a, b in zip(active, active[1:]) if b - a > 15]

    def stamp(t):
        local = min(len(audio) / SR, max(0, (t - trim / SR) / tempo))
        return round(float(offset + local), 3)

    cues = []
    for (display, _), item in zip(lines(script), aligned, strict=True):
        onset = item["start"]
        # Whisper 偶尔把整段停顿都归到下一词。以实际发声前约 80 ms 为字幕切换点。
        for a, b in gaps:
            if a - 0.06 <= onset <= b:
                onset = b - 0.08
                break
        start = stamp(onset)
        end = stamp(item["end"] + 0.22)
        if cues:
            if start <= cues[-1]["start"]:
                raise ValueError(f"识别时间重叠，需核听 {display}")
            if start - cues[-1]["end"] < 0.20:
                cues[-1]["end"] = start
        if end <= start:
            raise ValueError(f"识别时间超出语音范围，需核听 {display}")
        cues.append(dict(start=start, end=end, text=display))
    return audio, cues


def timestamp(t):
    minutes, ms = divmod(round(t * 1000), 60000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{ms // 1000:02d}.{ms % 1000:03d}"


def export(timeline, mix):
    level, peak = measure(mix)
    gain = min(-17 - level, -2 - peak)
    mix *= 10 ** (gain / 20)
    print(f"混音 {level + gain:.2f} LUFS，真峰值 {peak + gain:.2f} dBTP")
    with wave.open(str(CACHE / "mix.wav"), "wb") as wav:
        wav.setparams((1, 2, SR, 0, "NONE", "not compressed"))
        wav.writeframes(np.rint(mix * 32767).astype("<i2").tobytes())

    meta = [";FFMETADATA1"]
    vtt = ["WEBVTT", ""]
    for scene in timeline:
        title = scene["title"]
        for char in "\\=;#":
            title = title.replace(char, "\\" + char)
        meta.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={round(scene['start'] * FPS)}",
                f"END={round(scene['end'] * FPS)}",
                f"title={title}",
            ]
        )
        for cue in scene["cues"]:
            vtt.extend([f"{timestamp(cue['start'])} --> {timestamp(cue['end'])}", cue["text"], ""])
    _save(CACHE / "timeline.json", timeline)
    (CACHE / "chapters.txt").write_text("\n".join(meta) + "\n", encoding="utf-8")
    PREVIEW.mkdir(exist_ok=True)
    (PREVIEW / "l41.zh.vtt").write_text("\n".join(vtt), encoding="utf-8")
    print(f"{len(timeline)} 幕，{len(mix) // FRAME} 帧，{len(mix) / SR:.2f} 秒")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--align-only", action="store_true", help="仅预对齐已有旁白")
    parser.add_argument("--tempo", type=float, default=1.0, help="保调变速倍数，默认原速")
    args = parser.parse_args()
    missing, ready = [], []
    for name, title, script in scenes:
        path = audio_path(name, script)[0]
        if path.exists():
            ready.append((name, title, script, path, align(name, script, path)))
        else:
            missing.append(name)
    if missing:
        print("仅预对齐，等待旁白", ", ".join(missing))
    if missing or args.align_only:
        return

    cursor = 0
    timeline, parts = [], []
    for name, title, script, path, aligned in ready:
        audio, cues = prepare(script, path, aligned, (cursor + LEAD) / SR, args.tempo)
        size = LEAD + len(audio) + TAIL + (3 * SR if name == "quiz" else 0)
        if name == "refs":
            size = max(size, 12 * SR)
        size += -size % FRAME
        parts.append(np.pad(audio, (LEAD, size - LEAD - len(audio))))
        timeline.append(
            dict(name=name, title=title, start=cursor / SR, end=(cursor + size) / SR, cues=cues)
        )
        cursor += size
    export(timeline, np.concatenate(parts))


if __name__ == "__main__":
    main()
