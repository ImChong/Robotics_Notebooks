"""合成 6 幕完整中文旁白 + 06 号轻科技感 BGM，并基于 WordBoundary 输出逐字同步的 timeline.json 与 promo_short.srt。

运行方式（在 media/promo-short-video/ 下）：
    .venv/bin/python build_audio.py [--force]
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

NORM_CHAR_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")


def norm_chars(text: str) -> str:
    return "".join(NORM_CHAR_RE.findall(text)).lower()


async def synth_scene(text: str, mp3_path: Path, bounds_path: Path, tries: int = 4) -> list[dict]:
    """合成单幕旁白并捕获全部 WordBoundary 词级时间戳（秒）持久化到 JSON。"""
    for attempt in range(tries):
        try:
            comm = edge_tts.Communicate(text, VOICE, rate=RATE, boundary="WordBoundary")
            boundaries: list[dict] = []
            with open(mp3_path, "wb") as fh:
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        fh.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        offset_s = chunk["offset"] / 1e7
                        dur_s = chunk["duration"] / 1e7
                        boundaries.append(
                            {
                                "start": round(offset_s, 6),
                                "end": round(offset_s + dur_s, 6),
                                "text": chunk["text"],
                            }
                        )
            if not boundaries:
                raise RuntimeError(f"No WordBoundary events returned for {mp3_path.name}")
            bounds_path.write_text(json.dumps(boundaries, ensure_ascii=False, indent=2), encoding="utf-8")
            return boundaries
        except Exception as exc:
            if attempt == tries - 1:
                raise RuntimeError(f"edge-tts failed for {mp3_path.name}: {exc}") from exc
            await asyncio.sleep(1.5 * (attempt + 1))
    return []


def align_clauses_to_word_boundaries(
    scene_id: str,
    clauses: list[dict],
    boundaries: list[dict],
    speech_start: float,
    trim_start: float,
    speech_dur: float,
) -> tuple[list[dict], dict[str, float]]:
    """把每条分句的 speak 文本逐字符精确映射到 WordBoundary 真实人声时间区间。"""
    char_times: list[tuple[str, float, float]] = []
    for wb in boundaries:
        chars = norm_chars(wb["text"])
        if not chars:
            continue
        w_start = speech_start + (wb["start"] - trim_start)
        w_end = speech_start + (wb["end"] - trim_start)
        if w_end <= w_start:
            w_end = w_start + 0.04
        n = len(chars)
        for k, ch in enumerate(chars):
            c_s = w_start + (w_end - w_start) * (k / n)
            c_e = w_start + (w_end - w_start) * ((k + 1) / n)
            char_times.append((ch, c_s, c_e))

    pos = 0
    raw_items: list[dict] = []
    markers_abs: dict[str, float] = {}
    speech_end_limit = speech_start + speech_dur

    for clause in clauses:
        speak_norm = norm_chars(clause["speak"])
        if not speak_norm:
            continue
        end_pos = pos + len(speak_norm)
        if end_pos > len(char_times):
            raise RuntimeError(
                f"[{scene_id}] WordBoundary char pool exhausted before clause '{clause['speak']}' "
                f"(need {end_pos}, have {len(char_times)})"
            )
        slice_times = char_times[pos:end_pos]
        slice_str = "".join(item[0] for item in slice_times)
        if slice_str != speak_norm:
            raise RuntimeError(
                f"[{scene_id}] WordBoundary alignment mismatch on '{clause['speak']}': "
                f"expected '{speak_norm}', got '{slice_str}'"
            )
        c_start = max(speech_start, slice_times[0][1])
        c_end = min(speech_end_limit, slice_times[-1][2])
        if c_end <= c_start:
            c_end = min(speech_end_limit, c_start + 0.08)

        if clause.get("marker"):
            markers_abs[clause["marker"]] = c_start
        raw_items.append({"start": c_start, "end": c_end, "text": clause["display"]})
        pos = end_pos

    if pos != len(char_times):
        leftover = "".join(item[0] for item in char_times[pos:])
        raise RuntimeError(f"[{scene_id}] Unconsumed WordBoundary chars after alignment: '{leftover}'")

    # 平滑极短标点停顿（<=0.35s 延展至下句前 5ms 防闪烁），保持下句真实开口起始时间绝对不变
    aligned: list[dict] = []
    for idx, item in enumerate(raw_items):
        s_t = item["start"]
        e_t = item["end"]
        if idx > 0 and s_t < aligned[-1]["end"]:
            s_t = aligned[-1]["end"]
        if idx < len(raw_items) - 1:
            next_start = raw_items[idx + 1]["start"]
            gap = next_start - e_t
            if 0 < gap <= 0.35:
                e_t = min(e_t + 0.14, next_start - 0.005)
            elif gap < 0:
                e_t = max(s_t + 0.05, next_start)
        s_r = round(s_t, 3)
        e_r = round(max(s_r + 0.05, e_t), 3)
        if idx > 0 and s_r < aligned[-1]["end"]:
            s_r = aligned[-1]["end"]
            e_r = round(max(s_r + 0.05, e_r), 3)
        aligned.append({"start": s_r, "end": e_r, "text": item["text"]})

    # 确保所有分句严格单调不重叠
    for idx in range(len(aligned) - 1):
        if aligned[idx]["end"] > aligned[idx + 1]["start"]:
            aligned[idx]["end"] = aligned[idx + 1]["start"]

    return aligned, markers_abs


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
        bounds_json = SEG_DIR / f"{sc['id']}.boundaries.json"
        raw_wav = SEG_DIR / f"{sc['id']}.wav"
        trimmed_wav = SEG_DIR / f"{sc['id']}_trim.wav"

        if force or not raw_mp3.exists() or not bounds_json.exists():
            boundaries = await synth_scene(sc["narration"], raw_mp3, bounds_json)
        else:
            boundaries = json.loads(bounds_json.read_text(encoding="utf-8"))

        # 转 48kHz mono 并按首个/末尾 WordBoundary 做确定性切片，避免盲 silenceremove 产生时间漂移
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
        raw_dur = probe_duration(raw_wav)
        trim_start = max(0.0, boundaries[0]["start"] - 0.03)
        trim_end = min(raw_dur, boundaries[-1]["end"] + 0.14)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_wav),
                "-ss",
                f"{trim_start:.6f}",
                "-to",
                f"{trim_end:.6f}",
                "-c:a",
                "pcm_s16le",
                str(trimmed_wav),
            ],
            check=True,
        )

        speech_dur = probe_duration(trimmed_wav)
        scene_start = 0.0 if idx == 0 else cursor - SCENE_GAP * 0.5
        speech_start = cursor
        speech_end = cursor + speech_dur
        scene_end = speech_end + (OUTRO_TAIL if idx == len(SCENES) - 1 else SCENE_GAP * 0.5)

        aligned_subs, markers_abs = align_clauses_to_word_boundaries(
            sc["id"],
            sc["clauses"],
            boundaries,
            speech_start,
            trim_start,
            speech_dur,
        )
        subtitles_all.extend(aligned_subs)
        markers_rel = {k: round(v - scene_start, 3) for k, v in markers_abs.items()}

        scene_records.append(
            {
                "id": sc["id"],
                "title": sc["title"],
                "start": round(scene_start, 3),
                "end": round(scene_end, 3),
                "speech_start": round(speech_start, 3),
                "speech_end": round(speech_end, 3),
                "duration": round(scene_end - scene_start, 3),
                "trim_start": round(trim_start, 4),
                "markers": markers_rel,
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
        print(
            f"  {s['id']:17s}: {s['start']:6.2f}s -> {s['end']:6.2f}s ({s['duration']:.2f}s) "
            f"| words={s['boundary_count']} | markers={s['markers']}"
        )
    print(f"Subtitles count: {len(subtitles_all)}")


if __name__ == "__main__":
    asyncio.run(main())
