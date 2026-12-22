"""Check the reading paths a student can follow from the project roadmap."""

import re
from pathlib import Path

import pytest
from export_minimal import extract_body_markdown

ROADMAP = Path(__file__).resolve().parents[1] / "roadmap"
MAIN = ROADMAP / "motion-control.md"
TEXT = MAIN.read_text(encoding="utf-8")
DEPTH = sorted(ROADMAP.glob("depth-*.md"))
LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
SOURCES = ("../wiki/", "../sources/", "../examples/")


def checked_links(page, paragraph):
    """Follow all links in one exercise, including secondary lab and return links."""
    links = LINK.findall(paragraph)
    assert links, paragraph
    for label, href in links:
        name, _, anchor = href.partition("#")
        target = page.parent / name if name else page
        assert target.is_file(), href
        if anchor:
            content = TEXT if target == MAIN else target.read_text(encoding="utf-8")
            assert content.count(f'id="{anchor}"') == 1, href
            if anchor.startswith("module-m") and (code := re.search(r"M\d{2}", label)):
                assert anchor == f"module-{code[0].lower()}", (label, href)
    return {href for _, href in links}


def test_depth_index_covers_all_guides_once():
    index = TEXT.split('id="depth-optional-index"', 1)[1].split("\n## ", 2)[1]
    entries = re.findall(r"^\|\s*\[[^\]]+\]\((depth-[\w-]+\.md)(?:#study-guide)?\)", index, re.M)
    assert len(entries) >= 38
    assert sorted(entries) == [page.name for page in DEPTH]


@pytest.mark.parametrize("page", DEPTH, ids=lambda p: p.stem)
def test_depth_reading_guide(page):
    # The site removes the introductory bullets before rendering the body.
    text = extract_body_markdown(page.read_text(encoding="utf-8"))
    assert text.count('id="study-guide"') == 1
    intro, heading, _ = text.partition("## 路线一览")
    assert heading
    guide = intro.split('id="study-guide"', 1)[1]
    assert "## 按目标选读" in intro
    items = re.findall(r"^- \*\*(.+?)\*\*([^\n]+)", guide, re.M)
    assert [key for key, _ in items] == ["起步", "任务选读", "研究复现", "带回主线"]
    links = {}
    for key, body in items:
        assert re.search(r"\w", LINK.sub("", body)), key
        links[key] = checked_links(page, body)

    for key in ("起步", "研究复现"):
        assert any(url.startswith(SOURCES) for url in links[key])
    assert links["起步"] != links["研究复现"]
    assert re.search(r"T[1-5]", dict(items)["任务选读"])
    # The PCB route uses a named measurement exercise.
    assert any(url.startswith("#lab-") or url == "#pcb-measurement" for url in links["任务选读"])
    assert any(re.fullmatch(r"motion-control\.md#module-m\d{2}", url) for url in links["带回主线"])


@pytest.mark.parametrize("module", [f"M{n:02}" for n in range(13)])
def test_independent_comparison_per_module(module):
    start = TEXT.split(f'id="module-{module.lower()}"', 1)[1]
    section = re.split(r"^#{1,3} ", start, maxsplit=2, flags=re.M)[1]
    assert section.startswith(module)
    exercises = re.findall(r"^- \*\*独立实现与对照\*\*([^\n]+)", section, re.M)
    assert len(exercises) == 1
    exercise = exercises[0]
    assert re.search(r"[?？]", LINK.sub("", exercise))
    links = checked_links(MAIN, exercise)
    assert any(url.startswith(SOURCES) for url in links)


def test_equipment_entries_have_first_experiment_and_evidence():
    assert TEXT.count('id="equipment-start"') == 1
    section = TEXT.split('id="equipment-start"', 1)[1].split('id="module-entry"', 1)[0]
    rows = re.findall(r"^\*\*(.+?)\*\*([^\n]+)\n\n交付([^\n]+)", section, re.M)
    starts = {
        "CPU": ("m00", "T2"),
        "策略": ("m07", "T2"),
        "控制器": ("m04", "T3"),
        "实机": ("m08", "T4"),
    }
    assert len(rows) == len(starts)
    for profile, (module, level) in starts.items():
        [(task, evidence)] = [(t, e) for name, t, e in rows if profile in name]
        assert f"#module-{module}" in checked_links(MAIN, task)
        assert level in evidence
        if LINK.search(evidence):
            checked_links(MAIN, evidence)
        if profile == "实机":
            assert all(boundary in evidence for boundary in ("目标板", "台架", "整机"))
