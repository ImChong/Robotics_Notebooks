"""Build the Chinese project guide locally from the roadmap's CPU examples."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx as so
import soundfile as sf
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT.parents[2] / "examples/roadmap"
OUT = ROOT / "out"
NAME = "roadmap-project-guide"
FPS = 25
RATE = 44100
SAMPLES = RATE // FPS


def stamp(frame):
    millis = frame * (1000 // FPS)
    minutes, ms = divmod(millis, 60000)
    return f"{minutes // 60:02}:{minutes % 60:02}:{ms // 1000:02}.{ms % 1000:03}"


def narrate(story, model):
    """Pad each cue to an exact frame boundary and time all assets from the same clock."""
    voice = None
    clock = 0
    captions = ["WEBVTT", ""]
    chapters = [";FFMETADATA1"]
    images = []
    audio = []
    for index, part in enumerate(story):
        start = clock
        for step, cue in enumerate(part["steps"]):
            text = cue["voice"]
            phrase = cue.get("spoken", text)
            key = hashlib.sha256(phrase.encode()).hexdigest()[:20]
            path = OUT / f"{key}.wav"
            if not path.exists():
                if not voice:
                    if not model:
                        raise ValueError("pass --model with the path to vits-melo-tts-zh_en")
                    vits = so.OfflineTtsVitsModelConfig(
                        model=str(model / "model.onnx"),
                        lexicon=str(model / "lexicon.txt"),
                        tokens=str(model / "tokens.txt"),
                    )
                    voice = so.OfflineTts(
                        so.OfflineTtsConfig(
                            model=so.OfflineTtsModelConfig(vits=vits, num_threads=3)
                        )
                    )
                take = voice.generate(phrase, sid=0, speed=1.0)
                sf.write(path, take.samples, take.sample_rate)
            data, rate = sf.read(path)
            if (
                rate != RATE
                or data.ndim != 1
                or not np.isfinite(data).all()
                or np.max(np.abs(data)) < 0.01
            ):
                raise ValueError(f"bad audio in {path}")
            pause = 0.65 if step == len(part["steps"]) - 1 else 0.28
            frames = math.ceil((len(data) + RATE * pause) / SAMPLES)
            audio.append(np.pad(data, (0, frames * SAMPLES - len(data))))
            captions.extend([f"{stamp(clock)} --> {stamp(clock + frames)}", text, ""])
            images.append(f"file '{index}-{step}.png'\nduration {frames / FPS:.2f}")
            print(stamp(clock), part["chapter"], step + 1, flush=True)
            clock += frames
        chapters.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={start}",
                f"END={clock}",
                f"title={part['chapter']}",
            ]
        )
    samples = np.concatenate(audio)
    sf.write(OUT / "speech.wav", samples * (0.9 / np.max(np.abs(samples))), RATE)
    (OUT / "metadata.txt").write_text("\n".join(chapters) + "\n", encoding="utf8")
    (OUT / f"{NAME}.vtt").write_text("\n".join(captions), encoding="utf8")
    # Repeat the last still so the concat demuxer honors its duration.
    images.append(images[-1].splitlines()[0])
    (OUT / "frames.txt").write_text("\n".join(images) + "\n", encoding="utf8")
    return clock


def check_narrated_results():
    """Stop before rendering if the examples no longer match the recorded narration."""
    walk = json.loads((OUT / "run/summary.json").read_text(encoding="utf8"))
    identification = json.loads((OUT / "identify/summary.json").read_text(encoding="utf8"))
    runs = {
        r["condition"]: r for r in walk["runs"] if r["seed"] == 10 and r["controller"] == "feedback"
    }
    delayed = runs["delayed"]
    errors_mm = [
        round(value * 1000, 2)
        for value in (
            delayed["final_error_m"],
            delayed["com_rmse_m"],
            runs["repaired"]["com_rmse_m"],
        )
    ]
    counts = {
        r["controller"]: (r["passes"], r["starts"], r["falls"])
        for r in walk["comparisons"]
        if r["condition"] == "delayed"
    }
    if errors_mm != [0.10, 31.04, 0.82] or delayed["saturation_ratio"] != 0.16:
        raise ValueError("Update the error and saturation figures in chapters 1 and 2")
    if counts != {"feedback": (0, 5, 1), "bc": (0, 5, 1), "ppo": (0, 5, 2)}:
        raise ValueError("Update the delayed-condition comparison in chapter 5")
    speed = identification["speed_rmse_rad_s"]
    table = [
        round(speed[condition][model], 4)
        for condition in ("holdout", "load_change")
        for model in ("nominal", "fitted")
    ]
    if table != [0.4461, 0.0012, 0.1542, 0.4991]:
        raise ValueError("Update the load-transfer result in chapter 7")


def evidence():
    for script in ("run", "identify"):
        subprocess.run(
            [sys.executable, "-E", "-S", EXAMPLES / f"{script}.py", "--out", OUT / script],
            check=True,
        )
    check_narrated_results()
    with (OUT / "run/steps.csv").open(encoding="utf8", newline="") as file:
        rows = [
            r for r in csv.DictReader(file) if r["seed"] == "10" and r["controller"] == "feedback"
        ]
    traces = {}
    for condition in ("delayed", "repaired"):
        traces[condition] = [
            [float(r["t_s"]), 1000 * (float(r["x_m"]) - float(r["ref_x_m"]))]
            for r in rows
            if r["condition"] == condition
        ]
    return traces


def render(story, chrome):
    traces = evidence()
    with sync_playwright() as browser:
        session = browser.chromium.launch(executable_path=chrome)
        page = session.new_page(viewport=dict(width=1600, height=900), offline=True)
        page.set_content((ROOT / "frame.html").read_text(encoding="utf8"))
        for index, part in enumerate(story):
            for step in range(len(part["steps"])):
                page.evaluate("data => draw(data)", [story, index, step, traces])
                page.evaluate("document.fonts.ready")
                if page.evaluate(
                    "document.body.scrollHeight>900 || document.body.scrollWidth>1600 || document.querySelector('#subtitle').scrollHeight>126"
                ):
                    raise ValueError(f"slide overflow on {index}-{step}")
                page.screenshot(path=OUT / f"{index}-{step}.png")
        session.close()


def encode(frames):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-i",
            "frames.txt",
            "-i",
            "speech.wav",
            "-i",
            "metadata.txt",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map_chapters",
            "2",
            "-vf",
            f"fps={FPS},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "17",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            "-b:a",
            "112k",
            "-movflags",
            "+faststart",
            "-t",
            f"{frames / FPS:.2f}",
            f"{NAME}.mp4",
        ],
        cwd=OUT,
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", "0-0.png", "-q:v", "2", f"{NAME}.jpg"],
        cwd=OUT,
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--chrome", default=os.getenv("CHROME") or shutil.which("chromium"))
    parser.add_argument("--audio-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    story = json.loads((ROOT / "story.json").read_text(encoding="utf8"))
    frames = narrate(story, args.model)
    if not args.audio_only:
        render(story, args.chrome)
        encode(frames)
    print(stamp(frames))
