"""生成作者视角（视角 B）配音与 BGM 试听样本，并输出 audition.html 试听页。

运行方式（在 media/promo-short-video/ 下）：
    .venv/bin/python make_voice_samples.py
"""
import asyncio
import html
import json
import math
import os
import ssl
import struct
import subprocess
import sys
import wave
from pathlib import Path

import edge_tts
import edge_tts.communicate

from script_author import AUDITION_SUBTITLE, AUDITION_TEXT, AUDITION_TEXT_KOKORO

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out" / "voice-samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KOKORO_PYTHON = Path("/home/chong/.cache/explainer-video/venv/bin/python")
KOKORO_MODEL = Path("/home/chong/.cache/explainer-video/kokoro/kokoro-v1.0.onnx")
KOKORO_VOICES = Path("/home/chong/.cache/explainer-video/kokoro/voices-v1.0.bin")

_CA_BUNDLE = os.environ.get("SSL_CERT_FILE") or os.environ.get("TTS_CA_BUNDLE")
if _CA_BUNDLE:
    edge_tts.communicate._SSL_CTX = ssl.create_default_context(cafile=_CA_BUNDLE)


async def synth_edge(text: str, voice: str, rate: str, out_mp3: Path, tries: int = 4) -> None:
    for attempt in range(tries):
        try:
            comm = edge_tts.Communicate(text, voice, rate=rate)
            await comm.save(str(out_mp3))
            return
        except Exception as exc:
            if attempt == tries - 1:
                raise RuntimeError(f"edge-tts failed for {voice}: {exc}") from exc
            await asyncio.sleep(1.5 * (attempt + 1))


def synth_kokoro(text: str, voice: str, speed: float, out_mp3: Path) -> None:
    if not (KOKORO_PYTHON.exists() and KOKORO_MODEL.exists() and KOKORO_VOICES.exists()):
        raise RuntimeError("Kokoro offline environment not found under ~/.cache/explainer-video")
    tmp_wav = out_mp3.with_suffix(".tmp.wav")
    code = (
        "import sys, soundfile as sf; "
        "from kokoro_onnx import Kokoro; "
        "k = Kokoro(sys.argv[1], sys.argv[2]); "
        "samples, sr = k.create(sys.argv[3], voice=sys.argv[4], speed=float(sys.argv[5]), lang='cmn'); "
        "sf.write(sys.argv[6], samples, sr, subtype='PCM_16')"
    )
    subprocess.run(
        [str(KOKORO_PYTHON), "-c", code, str(KOKORO_MODEL), str(KOKORO_VOICES), text, voice, str(speed), str(tmp_wav)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ar", "48000", "-ac", "1", "-b:a", "192k", str(out_mp3)],
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)


def generate_tech_ambient_wav(duration_sec: float, out_wav: Path, sr: int = 48000) -> None:
    """用纯标准库合成一段无版权科技感氛围垫音（Am9 -> Fmaj7 -> Cmaj7 -> G6）。"""
    n_samples = int(duration_sec * sr)
    # (root_hz, chord_notes_hz)
    chords = [
        (110.00, [220.00, 261.63, 329.63, 392.00, 493.88]),  # Am9
        (87.31, [174.61, 220.00, 261.63, 329.63, 392.00]),   # Fmaj9
        (130.81, [261.63, 329.63, 392.00, 493.88]),          # Cmaj7
        (98.00, [196.00, 246.94, 293.66, 329.63]),           # G6
    ]
    chord_len = 3.6
    step_sec = 0.275  # 轻柔的 8 分音符科技脉冲 (~109 BPM)
    fade_in = 0.45
    fade_out = 1.25

    buf = bytearray()
    two_pi = 2.0 * math.pi
    for i in range(n_samples):
        t = i / sr
        c_idx = int(t / chord_len) % len(chords)
        c_local = t % chord_len
        root_hz, notes = chords[c_idx]

        # 温和的和弦包络，换和弦处平滑过渡
        c_env = min(1.0, c_local / 0.35) * min(1.0, (chord_len - c_local) / 0.35)
        c_env = 0.65 + 0.35 * c_env

        # 温暖低频 Pad（基音 + 微失谐双声部）
        pad = 0.0
        for idx, f in enumerate(notes):
            detune = 1.0 + (0.0018 if idx % 2 == 0 else -0.0018)
            pad += 0.16 * math.sin(two_pi * f * t) + 0.08 * math.sin(two_pi * f * detune * t)
        pad /= max(1, len(notes))
        sub = 0.22 * math.sin(two_pi * root_hz * t)

        # 柔和拨弦脉冲（无刺耳高频）
        step_idx = int(t / step_sec)
        step_t = t - step_idx * step_sec
        arp_f = notes[step_idx % len(notes)] * 1.0
        arp_env = (1.0 - math.exp(-step_t * 140.0)) * math.exp(-step_t * 8.5)
        arp = 0.14 * arp_env * (math.sin(two_pi * arp_f * t) + 0.25 * math.sin(two_pi * arp_f * 2.0 * t))

        env = 1.0
        if t < fade_in:
            env *= t / fade_in
        if t > duration_sec - fade_out:
            env *= max(0.0, (duration_sec - t) / fade_out)

        val = (pad * c_env + sub * c_env + arp) * env
        sample = max(-32767, min(32767, int(val * 12000)))
        buf += struct.pack("<h", sample)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))


def probe_duration(media_path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)],
        text=True,
    ).strip()
    return float(out)


def detect_volume(media_path: Path) -> dict[str, float]:
    res = subprocess.run(
        ["ffmpeg", "-i", str(media_path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    stats: dict[str, float] = {}
    for line in res.stderr.splitlines():
        if "mean_volume:" in line:
            stats["mean_db"] = float(line.split("mean_volume:")[1].split("dB")[0].strip())
        elif "max_volume:" in line:
            stats["max_db"] = float(line.split("max_volume:")[1].split("dB")[0].strip())
    return stats


def mix_voice_with_bgm(voice_mp3: Path, out_mp3: Path) -> None:
    voice_dur = probe_duration(voice_mp3)
    total_dur = voice_dur + 1.0
    raw_bgm = out_mp3.with_suffix(".bgm.wav")
    generate_tech_ambient_wav(total_dur, raw_bgm)

    # 先测量人声均值响度，让 BGM 稳稳压在人声下方约 21 dB（既能明显听出科技氛围，又完全不抢人声）
    v_stats = detect_volume(voice_mp3)
    b_stats = detect_volume(raw_bgm)
    target_bgm_mean = v_stats.get("mean_db", -18.0) - 21.0
    bgm_gain_db = target_bgm_mean - b_stats.get("mean_db", -24.0)

    filter_complex = (
        f"[0:a]aresample=48000,apad=pad_dur=1.0[v];"
        f"[1:a]aresample=48000,lowpass=f=2400,volume={bgm_gain_db:.2f}dB[b];"
        f"[v][b]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[out]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(voice_mp3),
            "-i",
            str(raw_bgm),
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-b:a",
            "192k",
            str(out_mp3),
        ],
        check=True,
    )
    raw_bgm.unlink(missing_ok=True)


def write_audition_html(records: list[dict]) -> Path:
    cards = []
    for r in records:
        cards.append(
            f"""
      <article class="card">
        <div class="card-head">
          <span class="badge">{html.escape(r['id'])}</span>
          <h2>{html.escape(r['title'])}</h2>
        </div>
        <p class="meta">引擎：{html.escape(r['engine'])} · 声线：<code>{html.escape(r['voice'])}</code> · 时长：{r['duration']:.2f}s · 响度：{r['mean_db']:.1f} dBFS</p>
        <p class="desc">{html.escape(r['note'])}</p>
        <audio controls preload="metadata" src="{html.escape(r['file'])}"></audio>
      </article>"""
        )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Robotics_Notebooks 宣传短视频 · 配音试听</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      margin: 0; padding: 32px 20px 56px;
      background: #0a0b0d; color: #f3f4f6;
      font-family: "Noto Sans SC", system-ui, -apple-system, sans-serif;
      line-height: 1.6;
    }}
    .wrap {{ max-width: 860px; margin: 0 auto; }}
    h1 {{ font-size: 26px; margin: 0 0 8px; color: #ffd166; }}
    .lead {{ color: #9ca3af; margin: 0 0 20px; }}
    .quote {{
      background: #14171f; border-left: 4px solid #ffd166;
      padding: 14px 18px; border-radius: 8px; margin-bottom: 24px;
      white-space: pre-line; color: #e5e7eb;
    }}
    .grid {{ display: grid; gap: 16px; }}
    .card {{
      background: #14171f; border: 1px solid #262b38; border-radius: 12px;
      padding: 16px 20px;
    }}
    .card-head {{ display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }}
    .badge {{
      background: #ffd166; color: #0a0b0d; font-weight: 700; font-size: 13px;
      padding: 2px 9px; border-radius: 999px;
    }}
    h2 {{ font-size: 18px; margin: 0; }}
    .meta {{ color: #93c5fd; font-size: 13px; margin: 4px 0 6px; }}
    .desc {{ color: #cbd5e1; font-size: 14px; margin: 0 0 12px; }}
    audio {{ width: 100%; height: 40px; }}
    code {{ background: #1e2330; padding: 2px 6px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Robotics_Notebooks 宣传短视频 · 作者视角配音试听</h1>
    <p class="lead">6 段样音均使用同一段开场钩子（约 12 秒），方便对比音色风格、引擎自然度及轻量 BGM 效果。</p>
    <div class="quote">{html.escape(AUDITION_SUBTITLE)}</div>
    <div class="grid">
      {"".join(cards)}
    </div>
  </div>
</body>
</html>
"""
    html_path = OUT_DIR / "audition.html"
    html_path.write_text(page, encoding="utf-8")
    return html_path


async def main() -> None:
    specs = [
        {
            "id": "01",
            "file": "01_edge_yunxi_upbeat.mp3",
            "title": "轻快极客男声（推荐安利/小红书/抖音）",
            "engine": "edge-tts（微软在线）",
            "voice": "zh-CN-YunxiNeural (+8%)",
            "kind": "edge",
            "voice_id": "zh-CN-YunxiNeural",
            "rate": "+8%",
            "note": "语调明快有精神，适合第一人称极客分享与快节奏短视频开头抓注意力。",
        },
        {
            "id": "02",
            "file": "02_edge_yunjian_steady.mp3",
            "title": "沉稳硬核男声（对齐仓库零基础系列）",
            "engine": "edge-tts（微软在线）",
            "voice": "zh-CN-YunjianNeural (+6%)",
            "kind": "edge",
            "voice_id": "zh-CN-YunjianNeural",
            "rate": "+6%",
            "note": "沉稳磁性、更有工程师质感，与仓库 zero-to-ppo-video 系列保持一致声线。",
        },
        {
            "id": "03",
            "file": "03_edge_xiaoxiao_clear.mp3",
            "title": "自然清亮女声",
            "engine": "edge-tts（微软在线）",
            "voice": "zh-CN-XiaoxiaoNeural (+6%)",
            "kind": "edge",
            "voice_id": "zh-CN-XiaoxiaoNeural",
            "rate": "+6%",
            "note": "咬字清晰亲和力强，适合偏科普/工具安利向受众。",
        },
        {
            "id": "04",
            "file": "04_kokoro_zm_yunxi_offline.mp3",
            "title": "本地离线男声（Kokoro）",
            "engine": "Kokoro ONNX（纯离线）",
            "voice": "zm_yunxi (1.05x)",
            "kind": "kokoro",
            "voice_id": "zm_yunxi",
            "speed": 1.05,
            "note": "纯本地模型生成、不依赖外网；可对比中英混读自然度。",
        },
        {
            "id": "05",
            "file": "05_kokoro_zf_xiaoxiao_offline.mp3",
            "title": "本地离线女声（Kokoro）",
            "engine": "Kokoro ONNX（纯离线）",
            "voice": "zf_xiaoxiao (1.05x)",
            "kind": "kokoro",
            "voice_id": "zf_xiaoxiao",
            "speed": 1.05,
            "note": "纯本地离线女声选项，用于与微软在线女声对比。",
        },
    ]

    edge_ok = True
    generated: list[dict] = []
    for s in specs:
        out_path = OUT_DIR / s["file"]
        if s["kind"] == "edge":
            try:
                await synth_edge(AUDITION_TEXT, s["voice_id"], s["rate"], out_path)
            except Exception as exc:
                edge_ok = False
                print(f"[WARN] {s['file']} failed: {exc}", file=sys.stderr)
                continue
        else:
            synth_kokoro(AUDITION_TEXT_KOKORO, s["voice_id"], s["speed"], out_path)

        dur = probe_duration(out_path)
        vol = detect_volume(out_path)
        generated.append({**s, "duration": dur, **vol})

    # 第 6 条：轻量科技氛围 BGM 混音对比（优先基于 01，若在线失败则回退到 04）
    base_for_bgm = OUT_DIR / ("01_edge_yunxi_upbeat.mp3" if (OUT_DIR / "01_edge_yunxi_upbeat.mp3").exists() else "04_kokoro_zm_yunxi_offline.mp3")
    bgm_out = OUT_DIR / "06_edge_yunxi_with_bgm.mp3"
    mix_voice_with_bgm(base_for_bgm, bgm_out)
    dur_6 = probe_duration(bgm_out)
    vol_6 = detect_volume(bgm_out)
    generated.append(
        {
            "id": "06",
            "file": bgm_out.name,
            "title": "轻快男声 + 原创科技氛围轻 BGM 对比版",
            "engine": f"基于 {base_for_bgm.name} + 程序合成科技 Pad",
            "voice": "zh-CN-YunxiNeural (+8%) + Tech Pad (-21 dB)",
            "note": "叠加极轻无版权科技氛围底音与柔和脉冲，可对比『纯人声干音』与『轻 BGM』听感。",
            "duration": dur_6,
            **vol_6,
        }
    )

    # 若 edge-tts 被拦截，补充离线 Kokoro 备选音色
    if not edge_ok:
        for extra_id, vname, label in [
            ("07", "zm_yunjian", "本地离线沉稳男声（Kokoro 补充）"),
            ("08", "zf_xiaobei", "本地离线女声（Kokoro 补充）"),
        ]:
            p = OUT_DIR / f"{extra_id}_kokoro_{vname}_offline.mp3"
            synth_kokoro(AUDITION_TEXT_KOKORO, vname, 1.05, p)
            generated.append(
                {
                    "id": extra_id,
                    "file": p.name,
                    "title": label,
                    "engine": "Kokoro ONNX（纯离线）",
                    "voice": f"{vname} (1.05x)",
                    "note": "edge-tts 在线接口不可用时的离线备选声线。",
                    "duration": probe_duration(p),
                    **detect_volume(p),
                }
            )

    html_path = write_audition_html(generated)
    summary_path = OUT_DIR / "manifest.json"
    summary_path.write_text(json.dumps(generated, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(generated)} samples in {OUT_DIR}")
    print(f"Audition page: {html_path}")
    for r in generated:
        print(f"  [{r['id']}] {r['file']} | {r['duration']:.2f}s | mean={r.get('mean_db', 0):.1f}dB | max={r.get('max_db', 0):.1f}dB")


if __name__ == "__main__":
    asyncio.run(main())
