"""合成 6 幕完整中文旁白 + 06 号轻科技感 BGM，并输出 timeline.json 与 promo_short.srt。

运行方式（在 media/promo-short-video/ 下）：
    .venv/bin/python build_audio.py
"""
import asyncio
import json
import os
import re
import ssl
import subprocess
import sys
from pathlib import Path

import edge_tts
import edge_tts.communicate

from make_voice_samples import detect_volume, generate_tech_ambient_wav, probe_duration
from script_author import REPO_FACTS, SCENES

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
SEG_DIR = OUT_DIR / "audio_segments"
SEG_DIR.mkdir(parents=True, exist_ok=True)

VOICE = "zh-CN-YunxiNeural"
RATE = "+8%"
SR = 48000
LEAD_IN = 0.25
SCENE_GAP = 0.35
OUTRO_TAIL = 1.60
FPS = 30
WIDTH = 1080
HEIGHT = 1920

_CA_BUNDLE = os.environ.get("SSL_CERT_FILE") or os.environ.get("TTS_CA_BUNDLE")
if _CA_BUNDLE:
    edge_tts.communicate._SSL_CTX = ssl.create_default_context(cafile=_CA_BUNDLE)

PROTECTED_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.,/%+-]*")


async def synth_scene(text: str, mp3_path: Path, tries: int = 4) -> list[dict]:
    """合成单幕旁白并返回 SentenceBoundary 时间事件（秒）。"""
    for attempt in range(tries):
        try:
            comm = edge_tts.Communicate(text, VOICE, rate=RATE, boundary="SentenceBoundary")
            boundaries: list[dict] = []
            with open(mp3_path, "wb") as fh:
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        fh.write(chunk["data"])
                    elif chunk["type"] == "SentenceBoundary":
                        boundaries.append(
                            {
                                "start": chunk["offset"] / 1e7,
                                "duration": chunk["duration"] / 1e7,
                                "text": chunk["text"],
                            }
                        )
            return boundaries
        except Exception as exc:
            if attempt == tries - 1:
                raise RuntimeError(f"edge-tts failed for {mp3_path.name}: {exc}") from exc
            await asyncio.sleep(1.5 * (attempt + 1))
    return []


def split_subtitle_chunks(raw_text: str, max_units: int = 17) -> list[str]:
    """将幕内字幕切分为短句块（<= ~17 视觉字宽），不断开英文词组与数字。"""
    # 先按换行与强标点分句
    raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    clauses: list[str] = []
    for ln in raw_lines:
        parts = re.split(r"(?<=[，。；：！？])|——|｜", ln)
        for p in parts:
            s = p.strip(" ，。；：！？·｜")
            if s:
                clauses.append(s)

    def visual_len(s: str) -> float:
        total = 0.0
        for ch in s:
            total += 0.55 if ord(ch) < 128 else 1.0
        return total

    def split_long_clause(s: str) -> list[str]:
        if visual_len(s) <= max_units + 2:
            return [s]
        # 保护英文/数字连续 token，不从中间切断
        protected = set()
        for m in PROTECTED_TOKEN_RE.finditer(s):
            for idx in range(m.start() + 1, m.end()):
                protected.add(idx)
        # 额外保护斜杠、箭头的紧凑短语
        for m in re.finditer(r"2D\s*/\s*3D|MPC\s*/\s*WBC|RL\s*/\s*IL|L-1\s*→\s*L12", s):
            for idx in range(m.start() + 1, m.end()):
                protected.add(idx)

        mid = len(s) // 2
        candidates = [
            i
            for i in range(1, len(s))
            if i not in protected and (s[i] in " 、·" or s[i - 1] in " 、·")
        ]
        if not candidates:
            candidates = [i for i in range(2, len(s) - 1) if i not in protected]
        cut = min(candidates, key=lambda idx: abs(idx - mid)) if candidates else mid
        left = s[:cut].strip(" 、·")
        right = s[cut:].strip(" 、·")
        out: list[str] = []
        if left:
            out.extend(split_long_clause(left) if visual_len(left) > max_units + 3 else [left])
        if right:
            out.extend(split_long_clause(right) if visual_len(right) > max_units + 3 else [right])
        return out

    final_chunks: list[str] = []
    for cl in clauses:
        final_chunks.extend(split_long_clause(cl))
    return final_chunks


def allocate_subtitles(chunks: list[str], speech_start: float, speech_dur: float) -> list[dict]:
    """按字符权重把分句字幕精确分配到该幕有效语音区间。"""
    if not chunks:
        return []
    weights = [max(2.0, sum(0.6 if ord(c) < 128 else 1.0 for c in ch)) for ch in chunks]
    total_w = sum(weights)
    cursor = speech_start
    items: list[dict] = []
    for idx, (ch, w) in enumerate(zip(chunks, weights)):
        dur = speech_dur * (w / total_w)
        end = speech_start + speech_dur if idx == len(chunks) - 1 else cursor + dur
        items.append({"start": round(cursor, 3), "end": round(end, 3), "text": ch})
        cursor = end
    return items


def format_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hh = ms_total // 3_600_000
    mm = (ms_total % 3_600_000) // 60_000
    ss = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def write_srt(subtitles: list[dict], srt_path: Path) -> None:
    lines = []
    for idx, sub in enumerate(subtitles, start=1):
        lines.append(f"{idx}\n{format_srt_ts(sub['start'])} --> {format_srt_ts(sub['end'])}\n{sub['text']}\n")
    srt_path.write_text("\n".join(lines), encoding="utf-8")


async def main() -> None:
    force = "--force" in sys.argv
    if force:
        for old_file in SEG_DIR.glob("s*.*"):
            old_file.unlink(missing_ok=True)
    scene_records = []
    subtitles_all = []
    concat_inputs: list[Path] = []

    def make_silence_wav(dur_sec: float, out_wav: Path) -> Path:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r={SR}:cl=mono",
                "-t",
                f"{dur_sec:.4f}",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ],
            check=True,
        )
        return out_wav

    lead_wav = make_silence_wav(LEAD_IN, SEG_DIR / "00_lead.wav")
    gap_wav = make_silence_wav(SCENE_GAP, SEG_DIR / "00_gap.wav")
    tail_wav = make_silence_wav(OUTRO_TAIL, SEG_DIR / "00_tail.wav")

    concat_inputs.append(lead_wav)
    cursor = LEAD_IN

    for idx, sc in enumerate(SCENES):
        raw_mp3 = SEG_DIR / f"{sc['id']}.mp3"
        raw_wav = SEG_DIR / f"{sc['id']}.wav"
        trimmed_wav = SEG_DIR / f"{sc['id']}_trim.wav"

        if force or not raw_mp3.exists():
            boundaries = await synth_scene(sc["narration"], raw_mp3)
        else:
            boundaries = []
        # 转 48kHz mono 并裁掉末尾过长静音拖尾，保证节奏紧凑
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_mp3),
                "-ar",
                str(SR),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(raw_wav),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_wav),
                "-af",
                "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.04,areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.08,areverse",
                "-c:a",
                "pcm_s16le",
                str(trimmed_wav),
            ],
            check=True,
        )

        speech_dur = probe_duration(trimmed_wav)
        if speech_dur < 1.0:
            trimmed_wav = raw_wav
            speech_dur = probe_duration(trimmed_wav)

        scene_start = 0.0 if idx == 0 else cursor - SCENE_GAP * 0.5
        speech_start = cursor
        speech_end = cursor + speech_dur
        scene_end = speech_end + (OUTRO_TAIL if idx == len(SCENES) - 1 else SCENE_GAP * 0.5)

        chunks = split_subtitle_chunks(sc["subtitle"])
        subtitles_all.extend(allocate_subtitles(chunks, speech_start, speech_dur))

        scene_records.append(
            {
                "id": sc["id"],
                "title": sc["title"],
                "start": round(scene_start, 3),
                "end": round(scene_end, 3),
                "speech_start": round(speech_start, 3),
                "speech_end": round(speech_end, 3),
                "duration": round(scene_end - scene_start, 3),
                "on_screen_badges": sc["on_screen_badges"],
                "boundary_count": len(boundaries),
            }
        )

        concat_inputs.append(trimmed_wav)
        cursor = speech_end
        if idx < len(SCENES) - 1:
            concat_inputs.append(gap_wav)
            cursor += SCENE_GAP

    concat_inputs.append(tail_wav)
    total_duration = cursor + OUTRO_TAIL

    # 拼接纯人声干音
    concat_list = SEG_DIR / "concat.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in concat_inputs), encoding="utf-8")
    voice_dry_wav = OUT_DIR / "voice_dry.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(voice_dry_wav)],
        check=True,
    )

    # 生成与总时长严格匹配的 06 号轻科技氛围 BGM，并按人声下压 21 dB 混音
    bgm_wav = OUT_DIR / "bgm_bed.wav"
    generate_tech_ambient_wav(total_duration, bgm_wav, sr=SR)
    v_stats = detect_volume(voice_dry_wav)
    b_stats = detect_volume(bgm_wav)
    target_bgm_mean = v_stats.get("mean_db", -18.0) - 21.0
    bgm_gain_db = target_bgm_mean - b_stats.get("mean_db", -24.0)

    master_wav = OUT_DIR / "master_audio.wav"
    master_mp3 = OUT_DIR / "master_audio.mp3"
    filter_complex = (
        f"[0:a]aresample={SR}[v];"
        f"[1:a]aresample={SR},lowpass=f=2400,volume={bgm_gain_db:.2f}dB[b];"
        f"[v][b]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[out]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(voice_dry_wav),
            "-i",
            str(bgm_wav),
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-c:a",
            "pcm_s16le",
            str(master_wav),
        ],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(master_wav), "-b:a", "192k", "-ar", str(SR), str(master_mp3)],
        check=True,
    )

    actual_dur = probe_duration(master_wav)
    # 将最后一条 scene_end 对齐精确音频时长
    if scene_records:
        scene_records[-1]["end"] = round(actual_dur, 3)
        scene_records[-1]["duration"] = round(actual_dur - scene_records[-1]["start"], 3)

    timeline = {
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "voice": f"{VOICE} ({RATE}) + Tech Ambient BGM (-21 dB)",
        "total_duration": round(actual_dur, 3),
        "total_frames": int(round(actual_dur * FPS)),
        "facts": REPO_FACTS,
        "scenes": scene_records,
        "subtitles": subtitles_all,
    }
    (OUT_DIR / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    write_srt(subtitles_all, OUT_DIR / "promo_short.srt")

    master_vol = detect_volume(master_mp3)
    print(f"Master audio ready: {master_mp3} ({actual_dur:.2f}s, {timeline['total_frames']} frames)")
    print(f"Volume: mean={master_vol.get('mean_db', 0):.1f}dB, max={master_vol.get('max_db', 0):.1f}dB")
    for s in scene_records:
        print(f"  {s['id']:14s}: {s['start']:6.2f}s -> {s['end']:6.2f}s ({s['duration']:.2f}s)")
    print(f"Subtitles count: {len(subtitles_all)}")


if __name__ == "__main__":
    asyncio.run(main())
