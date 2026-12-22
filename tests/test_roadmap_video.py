"""Check the original course links and the standalone guide's media files."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs/assets/video"
ROADMAP = (ROOT / "roadmap/motion-control.md").read_text(encoding="utf-8")
GUIDE = "roadmap-project-guide"
ORIGINAL = "roadmap-motion-control-explained"


def chapter_links(name):
    matches = re.findall(rf'{name}\.mp4#t=([\d.]+)">([\d:]+) ([^<]+)</a>', ROADMAP)
    for seconds, label, title in matches:
        display_seconds = sum(int(n) * 60**i for i, n in enumerate(reversed(label.split(":"))))
        assert display_seconds == int(float(seconds)), title
    return [(float(seconds), title) for seconds, _, title in matches]


def seconds(stamp):
    hour, minute, second = stamp.split(":")
    return 3600 * int(hour) + 60 * int(minute) + float(second)


def test_roadmap_only_features_the_original_course():
    assert ROADMAP.count("<video ") == 1
    assert f'src="assets/video/{ORIGINAL}.mp4"' in ROADMAP
    assert len(chapter_links(ORIGINAL)) == 24
    for path in ("README.md", "README.en.md", "roadmap/README.md", "roadmap/motion-control.md"):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert "#roadmap-video" in text
        assert "#project-video" not in text
        assert GUIDE not in text


def guide_timeline():
    script = ROOT / "media/roadmap-motion-control-video/project/story.json"
    story = json.loads(script.read_text(encoding="utf-8"))
    header, *captions = (MEDIA / f"{GUIDE}.vtt").read_text(encoding="utf-8").strip().split("\n\n")
    assert header == "WEBVTT"
    assert len(captions) == sum(len(part["steps"]) for part in story)
    assert (MEDIA / f"{GUIDE}.jpg").stat().st_size
    chapters = []
    end = 0.0
    cues = iter(captions)
    for part in story:
        chapters.append((end, part["chapter"]))
        for step in part["steps"]:
            timing, text = next(cues).split("\n", 1)
            start, finish = map(seconds, timing.split(" --> "))
            assert end == start < finish
            assert text == step["voice"]
            end = finish
    return chapters, end


def test_guide_captions_cover_the_script():
    chapters, end = guide_timeline()
    assert len(chapters) == 7
    assert end > chapters[-1][0]


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe is optional")
@pytest.mark.parametrize(("name", "count"), [(GUIDE, 7), (ORIGINAL, 24)])
def test_embedded_chapters(name, count):
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_chapters",
            "-show_entries",
            "stream=codec_type,duration",
            str(MEDIA / f"{name}.mp4"),
        ]
    )
    media = json.loads(result)
    chapters = media["chapters"]
    assert len(chapters) == count
    embedded = [(float(ch["start_time"]), ch["tags"]["title"]) for ch in chapters]
    if name == ORIGINAL:
        assert embedded == chapter_links(ORIGINAL)
    else:
        expected, end = guide_timeline()
        assert embedded == expected
        assert float(chapters[-1]["end_time"]) == end
        streams = {stream["codec_type"]: float(stream["duration"]) for stream in media["streams"]}
        for kind in ("video", "audio"):
            assert streams[kind] == pytest.approx(end, abs=0.04)
