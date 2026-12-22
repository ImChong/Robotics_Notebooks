"""用宣传视频的模型、音色及风格生成逐幕旁白。只有显式运行本脚本会调用付费 API。"""

import hashlib
import os
import sys
from pathlib import Path

from story import scenes

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "promo-short-video"))
import build_audio as promo  # noqa: E402

MODEL = "gemini-3.8-flash-tts"
VOICE = "Alnilam"


def lines(script):
    return [(s.split("|")[0], s.split("|")[-1]) for s in script.strip().splitlines()]


def audio_path(name, script):
    text = "".join(speech for _, speech in lines(script))
    key = hashlib.sha256((MODEL + VOICE + promo.GEMINI_STYLE + text).encode()).hexdigest()
    return ROOT / "cache" / f"{name}-{key[:12]}.wav", text


if __name__ == "__main__":
    from google import genai

    assert promo.GEMINI_MODEL == MODEL
    client = genai.Client(
        enterprise=True, project=os.environ["GOOGLE_CLOUD_PROJECT"], location="global"
    )
    for name, _, script in scenes:
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        path, text = audio_path(name, script)
        path.parent.mkdir(exist_ok=True)
        if not path.is_file():
            print("生成", name, flush=True)
            tmp = path.with_suffix(".part.wav")
            response = client.models.generate_content(
                model=MODEL,
                contents=[
                    {
                        "role": "user",
                        "parts": [{"text": text, "speech_metadata": {"style": promo.GEMINI_STYLE}}],
                    }
                ],
                config={
                    "response_modalities": ["AUDIO"],
                    "speech_config": {"voice_config": {"voice": VOICE}},
                },
            )
            tmp.write_bytes(response.candidates[0].content.parts[0].inline_data.data)
            if promo.probe_duration(tmp) < 1:
                raise ValueError(f"{name} 音频为空或过短")
            tmp.replace(path)
        print(name, len(text), round(promo.probe_duration(path), 2), flush=True)
