"""按幕合成一次 Alnilam 旁白供两种配色共用。此脚本调用 Google Cloud 计费服务。"""

import argparse
import os
import time
import wave
from concurrent.futures import ThreadPoolExecutor

from catalog import CACHE, MODEL, STYLE, VOICE, narration, read


def synth(job):
    from google import genai

    path, script = job
    if path.exists():
        return
    with genai.Client(
        enterprise=True, project=os.environ["GOOGLE_CLOUD_PROJECT"], location="global"
    ) as client:
        for attempt in range(3):
            try:
                result = client.models.generate_content(
                    model=MODEL,
                    contents=[
                        {
                            "role": "user",
                            "parts": [{"text": script, "speech_metadata": {"style": STYLE}}],
                        }
                    ],
                    config={
                        "response_modalities": ["AUDIO"],
                        "speech_config": {"voice_config": {"voice": VOICE}},
                    },
                )
                tmp = path.with_suffix(".part.wav")
                tmp.write_bytes(result.candidates[0].content.parts[0].inline_data.data)
                with wave.open(str(tmp), "rb") as f:
                    seconds = f.getnframes() / f.getframerate()
                    if seconds < 2 or f.getnchannels() != 1:
                        raise ValueError("音频无效")
                tmp.replace(path)
                print("OK", path.name, round(seconds, 2), len(script), flush=True)
                return
            except Exception as exc:
                print(
                    "请求失败",
                    path.name,
                    type(exc).__name__,
                    getattr(exc, "code", None),
                    flush=True,
                )
                if attempt == 2 or getattr(exc, "code", 0) in (400, 401, 402, 403):
                    raise
                time.sleep(4 * (attempt + 1))


def jobs(chapters):
    return [narration(n, j, s) for n in chapters if n != 9 for j, s in enumerate(read(n)["scenes"])]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("chapters", nargs="*", type=int)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(synth, jobs(args.chapters or range(1, 25))))
