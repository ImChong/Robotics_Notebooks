"""全栈成长主路线。字幕、读音、音频缓存与关键帧共用章节标识。"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "l41"
CACHE = ROOT / "cache"
OUT = ROOT / "out"
PREVIEW = ROOT / "preview"
MODEL = "gemini-3.8-flash-tts"
VOICE = "Alnilam"
STYLE = (
    "Clear, confident, informative Mandarin Chinese technical product narrator, "
    "steady studio pacing suitable for a crisp tutorial short video, "
    "natural pronunciation of English robotics acronyms like VLA, 2D, 3D, MIT, and Robotics Notebooks."
)
FPS = 25
SR = 48000


def read(n):
    raw = json.loads((ROOT / "chapters" / f"{n:02d}.json").read_text())
    if raw["n"] != n or not raw["refs"]:
        raise ValueError(f"{n} 编号或来源缺失")
    assert raw["scenes"], n
    for j, scene in enumerate(raw["scenes"]):
        assert len(scene["rows"]) == 3 and all(len(r) == 2 for r in scene["rows"]), (n, j)
        assert len(scene["lines"]) >= 3
    return raw


def narration(n, j, scene):
    name = f"{n:02d}-{j + 1:02d}"
    script = "".join(s.split("|")[-1] for s in scene["lines"])
    digest = hashlib.sha256((MODEL + VOICE + STYLE + script).encode()).hexdigest()[:12]
    return CACHE / f"{name}-{digest}.wav", script


def save(path, value):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


# 章节编号只用于定位。屏幕上一直用同一项任务串起各段。
def stage(n):
    return next(i for i, last in enumerate((3, 7, 12, 17, 21, 24)) if n <= last)


STAGES = ("认清任务", "伸手对准", "迈步站稳", "学习动作", "看懂指令", "检查结果")
