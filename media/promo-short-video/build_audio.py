"""合成 6 幕完整中文旁白（默认 Google GenAI `gemini-3.8-flash-tts` + `Alnilam`）+ 06 号轻科技感 BGM，
并输出逐字对齐的 timeline.json 与 promo_short.srt。

运行方式（在 media/promo-short-video/ 下）：
    .venv/bin/python build_audio.py [--engine=gemini|edge] [--voice=Alnilam] [--force] [--only=s1_hook_home,...]
"""
import asyncio
import base64
import json
import os
import re
import ssl
import subprocess
import sys
import time
import wave
from pathlib import Path

import edge_tts
import edge_tts.communicate
import numpy as np

from make_voice_samples import detect_volume, generate_tech_ambient_wav, probe_duration
from script_author import REPO_FACTS, SCENES

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"

WHISPER_PY = Path("/home/chong/.cache/explainer-video/venv/bin/python")
ALIGN_SCRIPT = HERE / "align_whisper.py"

GEMINI_MODEL = "gemini-3.8-flash-tts"
GEMINI_DEFAULT_VOICE = "Alnilam"
GEMINI_STYLE = (
    "Clear, confident, informative Mandarin Chinese technical product narrator, "
    "steady studio pacing suitable for a crisp tutorial short video, "
    "natural pronunciation of English robotics acronyms like VLA, 2D, 3D, MIT, and Robotics Notebooks."
)

EDGE_VOICE = "zh-CN-YunxiNeural"
EDGE_RATE = "+8%"

SR = 48000
LEAD_IN = 0.25
SCENE_GAP = 0.35
OUTRO_TAIL = 1.60
FPS = 30
WIDTH = 1080
HEIGHT = 1920
TARGET_VOICE_MEAN_DB = -19.0

_CA_BUNDLE = os.environ.get("SSL_CERT_FILE") or os.environ.get("TTS_CA_BUNDLE")
if _CA_BUNDLE:
    edge_tts.communicate._SSL_CTX = ssl.create_default_context(cafile=_CA_BUNDLE)

NORM_CHAR_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")


def norm_chars(text: str) -> str:
    return "".join(NORM_CHAR_RE.findall(text)).lower()


def trim_and_normalize_wav(raw_wav: Path, out_wav: Path) -> tuple[float, float, float]:
    """用确定性 PCM RMS 能量包络裁掉首尾长静音，并归一化各幕人声响度。"""
    with wave.open(str(raw_wav), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw_dur = n_frames / float(sr)
        samples = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32768.0

    win = max(1, int(sr * 0.02))
    rms = np.sqrt(np.convolve(samples * samples, np.ones(win, dtype=np.float32) / win, mode="same"))
    active = np.where(rms > 0.008)[0]
    if len(active) == 0:
        trim_start = 0.0
        trim_end = raw_dur
    else:
        trim_start = max(0.0, float(active[0]) / sr - 0.04)
        trim_end = min(raw_dur, float(active[-1]) / sr + 0.14)

    pre_wav = out_wav.with_name(out_wav.stem + "_pre.wav")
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
            str(pre_wav),
        ],
        check=True,
    )
    vol = detect_volume(pre_wav)
    mean_db = vol.get("mean_db", TARGET_VOICE_MEAN_DB)
    max_db = vol.get("max_db", -2.0)
    gain_db = max(-6.0, min(8.0, TARGET_VOICE_MEAN_DB - mean_db))
    if max_db + gain_db > -1.5:
        gain_db = min(gain_db, -1.5 - max_db)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(pre_wav),
            "-af",
            f"volume={gain_db:.2f}dB",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
    )
    pre_wav.unlink(missing_ok=True)
    return trim_start, trim_end, probe_duration(out_wav)


def synth_scene_gemini(client, text: str, wav_path: Path, voice: str = GEMINI_DEFAULT_VOICE, tries: int = 4) -> None:
    """调用 Google GenAI `gemini-3.8-flash-tts` 生成单幕 WAV（24kHz mono 16-bit PCM）。"""
    for attempt in range(tries):
        try:
            interaction = client.interactions.create(
                model=GEMINI_MODEL,
                input=[
                    {
                        "type": "user_input",
                        "content": [
                            {
                                "type": "text",
                                "text": text,
                                "annotations": [
                                    {
                                        "type": "speech_metadata",
                                        "style": GEMINI_STYLE,
                                    }
                                ],
                            }
                        ],
                    }
                ],
                response_format={"type": "audio"},
                generation_config={
                    "speech_config": [
                        {"voice": voice},
                    ]
                },
                timeout=75.0,
            )
            audio = getattr(interaction, "output_audio", None)
            if audio is None or not getattr(audio, "data", None):
                status = getattr(interaction, "status", "unknown")
                raise RuntimeError(f"Empty output_audio from {GEMINI_MODEL} (status={status})")
            raw_data = audio.data
            pcm_bytes = base64.b64decode(raw_data) if isinstance(raw_data, str) else bytes(raw_data)
            if pcm_bytes[:4] == b"RIFF":
                wav_path.write_bytes(pcm_bytes)
            else:
                # 兜底：若返回裸 PCM 则封装 WAV 头
                with wave.open(str(wav_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(24000)
                    wf.writeframes(pcm_bytes)
            return
        except Exception as exc:
            if attempt == tries - 1:
                raise RuntimeError(f"Gemini TTS failed for {wav_path.name}: {exc}") from exc
            wait_s = 2.0 * (attempt + 1)
            print(f"  [retry {attempt + 1}/{tries}] {wav_path.name}: {exc} -> wait {wait_s:.1f}s")
            time.sleep(wait_s)


async def synth_scene_edge(text: str, mp3_path: Path, bounds_path: Path, tries: int = 4) -> list[dict]:
    """兼容备用：调用 edge-tts 生成 MP3 并捕获 WordBoundary 词级时间戳。"""
    for attempt in range(tries):
        try:
            comm = edge_tts.Communicate(text, EDGE_VOICE, rate=EDGE_RATE, boundary="WordBoundary")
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
    """edge-tts 模式专用：WordBoundary 逐字映射对齐。"""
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
        slice_times = char_times[pos:end_pos]
        slice_str = "".join(item[0] for item in slice_times)
        if slice_str != speak_norm:
            raise RuntimeError(f"[{scene_id}] WordBoundary mismatch on '{clause['speak']}': got '{slice_str}'")
        c_start = max(speech_start, slice_times[0][1])
        c_end = min(speech_end_limit, slice_times[-1][2])
        if c_end <= c_start:
            c_end = min(speech_end_limit, c_start + 0.08)
        if clause.get("marker"):
            markers_abs[clause["marker"]] = c_start
        raw_items.append({"start": c_start, "end": c_end, "text": clause["display"]})
        pos = end_pos

    if pos != len(char_times):
        raise RuntimeError(f"[{scene_id}] Unconsumed WordBoundary chars")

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


def parse_flag(prefix: str, default: str) -> str:
    for arg in sys.argv[1:]:
        if arg.startswith(prefix):
            return arg[len(prefix) :].strip()
    return default


async def main() -> None:
    engine = parse_flag("--engine=", "gemini").lower()
    voice = parse_flag("--voice=", GEMINI_DEFAULT_VOICE if engine == "gemini" else EDGE_VOICE)
    only_raw = parse_flag("--only=", "")
    only_set = {s.strip() for s in only_raw.split(",") if s.strip()} if only_raw else None
    force = "--force" in sys.argv

    if engine == "gemini":
        seg_dir = OUT_DIR / f"audio_segments_gemini_{voice.lower()}"
    else:
        seg_dir = OUT_DIR / "audio_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    gemini_client = None
    if engine == "gemini":
        from google import genai

        gemini_client = genai.Client(http_options={"api_version": "v1beta"})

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

    lead_wav = make_silence_wav(LEAD_IN, seg_dir / "00_lead.wav")
    gap_wav = make_silence_wav(SCENE_GAP, seg_dir / "00_gap.wav")
    tail_wav = make_silence_wav(OUTRO_TAIL, seg_dir / "00_tail.wav")

    concat_inputs: list[Path] = [lead_wav]
    cursor = LEAD_IN
    scene_records = []
    subtitles_all = []
    whisper_req_scenes = []
    edge_meta = {}

    for idx, sc in enumerate(SCENES):
        sid = sc["id"]
        need_regen = (force or only_set is not None) and (only_set is None or sid in only_set)
        raw_wav = seg_dir / f"{sid}.wav"
        trimmed_wav = seg_dir / f"{sid}_trim.wav"

        if engine == "gemini":
            src_gemini_wav = seg_dir / f"{sid}_raw24k.wav"
            if need_regen or not src_gemini_wav.exists():
                print(f"[{idx + 1}/{len(SCENES)}] Synthesizing {sid} via {GEMINI_MODEL} (voice={voice}) ...", flush=True)
                synth_scene_gemini(gemini_client, sc["narration_gemini"], src_gemini_wav, voice=voice)
            else:
                print(f"[{idx + 1}/{len(SCENES)}] Reusing cached {src_gemini_wav.name}", flush=True)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src_gemini_wav),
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
            trim_start, trim_end, speech_dur = trim_and_normalize_wav(raw_wav, trimmed_wav)
        else:
            raw_mp3 = seg_dir / f"{sid}.mp3"
            bounds_json = seg_dir / f"{sid}.boundaries.json"
            if need_regen or not raw_mp3.exists() or not bounds_json.exists():
                boundaries = await synth_scene_edge(sc["narration"], raw_mp3, bounds_json)
            else:
                boundaries = json.loads(bounds_json.read_text(encoding="utf-8"))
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
            edge_meta[sid] = boundaries

        scene_start = 0.0 if idx == 0 else cursor - SCENE_GAP * 0.5
        speech_start = cursor
        speech_end = cursor + speech_dur
        scene_end = speech_end + (OUTRO_TAIL if idx == len(SCENES) - 1 else SCENE_GAP * 0.5)

        scene_records.append(
            {
                "id": sid,
                "title": sc["title"],
                "start": round(scene_start, 3),
                "end": round(scene_end, 3),
                "speech_start": round(speech_start, 3),
                "speech_end": round(speech_end, 3),
                "duration": round(scene_end - scene_start, 3),
                "trim_start": round(trim_start, 4),
                "trim_end": round(trim_end, 4),
                "markers": {},
                "on_screen_badges": sc["on_screen_badges"],
                "boundary_count": 0,
            }
        )
        whisper_req_scenes.append(
            {
                "id": sid,
                "wav_path": str(trimmed_wav.resolve()),
                "clauses": sc["clauses"],
                "speech_start": speech_start,
                "scene_start": scene_start,
            }
        )

        concat_inputs.append(trimmed_wav)
        cursor = speech_end
        if idx < len(SCENES) - 1:
            concat_inputs.append(gap_wav)
            cursor += SCENE_GAP

    concat_inputs.append(tail_wav)
    total_duration = cursor + OUTRO_TAIL

    # 对齐字幕与 markers
    if engine == "gemini":
        if not WHISPER_PY.exists():
            raise RuntimeError(f"Whisper python not found: {WHISPER_PY}")
        req_path = seg_dir / "whisper_align_req.json"
        res_path = seg_dir / "whisper_align_res.json"
        req_path.write_text(json.dumps({"scenes": whisper_req_scenes}, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Running faster-whisper word-level forced alignment across all 6 scenes ...")
        subprocess.run(
            [str(WHISPER_PY), str(ALIGN_SCRIPT), "--input", str(req_path), "--output", str(res_path)],
            check=True,
        )
        res_data = json.loads(res_path.read_text(encoding="utf-8"))
        for rec, wres in zip(scene_records, res_data["scenes"]):
            rec["markers"] = wres["markers"]
            rec["boundary_count"] = wres["words_count"]
            rec["whisper_match_ratio"] = wres["match_ratio"]
            rec["whisper_recognized"] = wres["recognized_text"]
            subtitles_all.extend(wres["subtitles"])
            print(f"  [align] {rec['id']:17s}: match={wres['match_ratio']:.3f} | asr={wres['recognized_text']}")
            if wres["match_ratio"] < 0.72:
                raise RuntimeError(
                    f"Low alignment score ({wres['match_ratio']}) on {rec['id']} — inspect audio/ASR and re-synthesize with --only={rec['id']}"
                )
    else:
        for rec, wreq in zip(scene_records, whisper_req_scenes):
            sid = rec["id"]
            aligned_subs, markers_abs = align_clauses_to_word_boundaries(
                sid,
                wreq["clauses"],
                edge_meta[sid],
                wreq["speech_start"],
                rec["trim_start"],
                rec["speech_end"] - rec["speech_start"],
            )
            subtitles_all.extend(aligned_subs)
            rec["markers"] = {k: round(v - rec["start"], 3) for k, v in markers_abs.items()}
            rec["boundary_count"] = len(edge_meta[sid])

    # 跨场景最终单调保护（防四舍五入产生任何边界重叠）
    for idx in range(len(subtitles_all) - 1):
        if subtitles_all[idx]["end"] > subtitles_all[idx + 1]["start"]:
            subtitles_all[idx]["end"] = subtitles_all[idx + 1]["start"]

    # 拼接纯人声干音并混入 06 号轻科技氛围 BGM (-21 dB)
    concat_list = seg_dir / "concat.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in concat_inputs), encoding="utf-8")
    voice_dry_wav = OUT_DIR / "voice_dry.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(voice_dry_wav)],
        check=True,
    )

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
    if scene_records:
        scene_records[-1]["end"] = round(actual_dur, 3)
        scene_records[-1]["duration"] = round(actual_dur - scene_records[-1]["start"], 3)

    voice_desc = (
        f"Google GenAI {GEMINI_MODEL} ({voice}) + Tech Ambient BGM (-21 dB)"
        if engine == "gemini"
        else f"{EDGE_VOICE} ({EDGE_RATE}) + Tech Ambient BGM (-21 dB)"
    )
    timeline = {
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "voice": voice_desc,
        "total_duration": round(actual_dur, 3),
        "total_frames": int(round(actual_dur * FPS)),
        "facts": REPO_FACTS,
        "scenes": scene_records,
        "subtitles": subtitles_all,
    }
    (OUT_DIR / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    write_srt(subtitles_all, OUT_DIR / "promo_short.srt")

    master_vol = detect_volume(master_mp3)
    print(f"\nMaster audio ready: {master_mp3} ({actual_dur:.2f}s, {timeline['total_frames']} frames)")
    print(f"Voice engine: {voice_desc}")
    print(f"Volume: mean={master_vol.get('mean_db', 0):.1f}dB, max={master_vol.get('max_db', 0):.1f}dB")
    for s in scene_records:
        print(
            f"  {s['id']:17s}: {s['start']:6.2f}s -> {s['end']:6.2f}s ({s['duration']:.2f}s) "
            f"| words={s['boundary_count']} | markers={s['markers']}"
        )
    print(f"Subtitles count: {len(subtitles_all)}")


if __name__ == "__main__":
    asyncio.run(main())
