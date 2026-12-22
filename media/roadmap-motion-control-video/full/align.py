"""从逐幕的录音生成本地时间码和响度统一的单声道 PCM。"""

import json
import sys

from catalog import CACHE, FPS, PILOT, SR, narration, read, save

sys.path.insert(0, str(PILOT))
import timeline as pilot  # noqa: E402

pilot.CACHE = CACHE


def process(n, j, scene):
    path, _ = narration(n, j, scene)
    if not path.exists():
        return False
    meta = path.with_suffix(".json")
    pcm = path.with_suffix(".pcm")
    if meta.is_file() and pcm.is_file() and meta.stat().st_mtime > path.stat().st_mtime:
        record = json.loads(meta.read_text())
        text = [c["text"] for c in record["cues"]]
        if text == [
            line.split("|")[0] for line in scene["lines"]
        ] and pcm.stat().st_size == 2 * record["frames"] * (SR // FPS):
            return True
    name = path.stem[:5]
    script = "\n".join(scene["lines"])
    aligned = pilot.align(name, script, path)
    audio, cues = pilot.prepare(script, path, aligned, 0.32, 1)
    head = int(0.32 * SR)
    # 章节入口多留一点看题时间，揭晓答案前留独立思考时间。
    rest = 3.1 if j == len(read(n)["scenes"]) - 2 else 0.56
    frame = SR // FPS
    length = ((head + len(audio) + int(rest * SR) + frame - 1) // frame) * frame
    with pcm.open("wb") as f:
        f.write(bytes(2 * head))
        f.write((audio.clip(-0.999, 0.999) * 32767).round().astype("<i2").tobytes())
        f.write(bytes(2 * (length - len(audio) - head)))
    save(meta, dict(frames=length // frame, cues=cues))
    return True


def prepare(numbers):
    for n in numbers:
        if n == 9:
            continue
        for j, s in enumerate(read(n)["scenes"]):
            if not process(n, j, s):
                raise FileNotFoundError(narration(n, j, s)[0])


if __name__ == "__main__":
    prepare(map(int, sys.argv[1:]) if sys.argv[1:] else range(1, 25))
