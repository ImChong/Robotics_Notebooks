"""Regression tests for the generated first paragraph of detail pages."""

from pathlib import Path

import pytest
from detail_resources import PREFIX, detail_resources, with_resource_links
from export_minimal import ROOT, build_item, collect_reference_sources
from scaffold_wiki_page import build_skeleton
from search_indexing import strip_frontmatter

ENTITY = Path("wiki/entities/paper-demo.md")
SITE = "https://openvla.github.io/"
PAPER = "https://arxiv.org/abs/2406.09246"
REPO = "https://github.com/openvla/openvla"


def test_declared_resources_win_and_are_ordered_and_deduplicated(tmp_path):
    meta = {
        "code": REPO,
        "github": REPO.upper().replace("HTTPS", "https") + ".git",
        "arxiv": "2406.09246v2",
        "papers": ["https://arxiv.org/pdf/2406.09246.pdf", "2406.09246"],
        "project_page": SITE + "?utm_source=share",
        "project": SITE,
        "weights": "https://huggingface.co/openvla/openvla-7b",
    }
    body = "[项目页](https://another.org/)\n\n## 参考来源\n[代码](https://github.com/lab/ref)"
    actual = with_resource_links(tmp_path / ENTITY, meta, body, tmp_path)
    assert actual == (
        f"{PREFIX} [项目主页]({SITE}) · [arXiv]({PAPER}) · [GitHub]({REPO})"
        " · [模型权重](https://huggingface.co/openvla/openvla-7b)\n\n" + body
    )
    assert with_resource_links(tmp_path / ENTITY, meta, actual, tmp_path) == actual


def test_invalid_unreleased_or_unrelated_resources_are_omitted(tmp_path):
    meta = {
        "arxiv": ["XXXX.XXXXX", "2612.2717", "2413.00201"],
        "project": [
            "https://example.com",
            "https://lab.org/placeholder",
            "javascript:alert(1)",
            "https://name@lab.org",
            "https://host.org/a)[unsafe](https://other.org",
            "https://lab.org:bad/path",
            "https://imchong.github.io/Robotics_Notebooks/",
            "https://github.com/owner/repo",
        ],
        "code": [REPO, "https://github.com/Org", "https://github.com/lab/TODO"],
    }
    body = (
        f"仅有 README，占位仓库 [代码]({REPO})\n\n"
        f"第三方实现 [项目主页]({SITE})\n\n"
        f"```md\n| 论文 | {PAPER} |\n```\n\n"
        f"## 参考来源\n| 项目页 | {SITE} |"
    )
    assert with_resource_links(tmp_path / ENTITY, meta, body, tmp_path) == body


def test_excluded_url_stays_in_references_and_has_no_empty_row(tmp_path, monkeypatch):
    monkeypatch.setattr("detail_resources._unavailable_urls", lambda: {SITE.rstrip("/")})
    body = f"正文\n\n## 参考来源\n- [原始记录]({SITE})"
    assert with_resource_links(tmp_path / ENTITY, {"project": SITE}, body, tmp_path) == body


def test_only_the_repeated_link_list_in_the_lead_is_collapsed(tmp_path):
    lead = f"**OpenVLA**（论文，今译，[项目页]({SITE})，[代码]({REPO})）"
    rest = f"\n\n## 实验\n{lead}\n\n## 参考来源\n- [项目页]({SITE})"
    actual = with_resource_links(tmp_path / ENTITY, {}, lead + rest, tmp_path)
    assert actual.endswith("\n\n**OpenVLA**（论文，今译）" + rest)
    assert actual.count(SITE) == 3


def test_labeled_legacy_fields_exclude_ambiguous_urls_and_comparison_pages(tmp_path):
    body = (
        f"## 基本信息\n| 项目主页 | {SITE} |\n| 论文 | {PAPER} |\n"
        f"| 代码 | {REPO} |\n| 代码 | https://github.com/lab/other |"
    )
    assert detail_resources(tmp_path / ENTITY, {}, body, tmp_path) == [
        ("项目主页", SITE),
        ("arXiv", PAPER),
    ]
    comparison = tmp_path / "wiki/comparisons/demo.md"
    assert not detail_resources(comparison, {}, body, tmp_path)
    assert detail_resources(
        comparison, {"papers": ["2406.09246", "1506.02438"]}, body, tmp_path
    ) == [
        ("arXiv 1", PAPER),
        ("arXiv 2", "https://arxiv.org/abs/1506.02438"),
    ]


def test_only_an_identified_fully_read_original_can_supply_a_method_paper(tmp_path):
    path = tmp_path / "wiki/methods/demo.md"
    archive = tmp_path / "sources/papers/demo_reading.md"
    archive.parent.mkdir(parents=True)
    entry = "../../sources/papers/demo_reading.md"
    meta = {"original": entry}
    body = f"正文\n\n## 参考来源\n<{PAPER}>"
    archive.write_text(f"- **原文：** <{PAPER}>\n- **通读：** 未完成\n")
    assert not detail_resources(path, meta, body, tmp_path)
    archive.write_text(
        f"- **原文：** <{PAPER}>\n- **通读：** 已完成\n\n## 摘录\n- **项目页：** {SITE}"
    )
    assert detail_resources(path, meta, body, tmp_path) == [("arXiv", PAPER)]
    assert not detail_resources(path, meta, "正文", tmp_path)
    assert not detail_resources(path.with_name("other.md"), meta, body, tmp_path)
    assert not detail_resources(path, {"original": [entry, entry]}, body, tmp_path)
    outside = tmp_path / "papers/demo_reading.md"
    outside.parent.mkdir()
    outside.write_text(archive.read_text())
    assert not detail_resources(path, {"original": "../../papers/demo_reading.md"}, body, tmp_path)


@pytest.mark.parametrize(
    ("page", "labels"),
    [
        ("entities/paper-openvla", ["项目主页", "arXiv", "GitHub", "模型权重"]),
        ("entities/mujoco", ["项目主页", "DOI", "GitHub", "官方文档"]),
        ("entities/dataset-galaxea-open-world", ["项目主页", "arXiv", "数据集"]),
        ("entities/aloha", ["项目主页", "arXiv", "GitHub", "搭建教程"]),
        ("methods/gae", ["arXiv"]),
    ],
)
def test_representative_exports_preserve_sources(page, labels):
    path = ROOT / "wiki" / (page + ".md")
    item = build_item(path)
    first, _, rest = item["content_markdown"].partition("\n\n")
    assert first.startswith(PREFIX)
    assert [part.split("](")[0] for part in first.split("[")[1:]] == labels
    if page == "entities/mujoco":
        assert "[DOI](https://doi.org/10.1109/IROS.2012.6386109)" in first
    assert "参考来源" in rest
    assert item["source_links"] == collect_reference_sources(
        strip_frontmatter(path.read_text()), path
    )
    assert PREFIX not in item["summary"]


def test_new_paper_skeleton_teaches_fields_without_fabricating_urls():
    skeleton = build_skeleton("entity", "Paper", paper=True)
    assert "project / arxiv" in skeleton
    assert "https://example.com" not in skeleton and 'arxiv: "TODO"' not in skeleton


def test_shared_archive_is_not_the_homepage_of_another_entity(tmp_path):
    page = tmp_path / "wiki/entities/vendor.md"
    page.parent.mkdir(parents=True)
    page.with_name("openvla.md").write_text("# OpenVLA")
    source = tmp_path / "sources/sites/openvla.md"
    source.parent.mkdir(parents=True)
    source.write_text(f"# OpenVLA\n- **项目页：** {SITE}\n- **通读：** 已完成\n")
    meta = {"original": "../../sources/sites/openvla.md"}
    assert not detail_resources(page, meta, f"案例 <{SITE}>", tmp_path)
    assert detail_resources(page.with_name("openvla.md"), meta, "正文", tmp_path) == [
        ("项目主页", SITE)
    ]


def test_archive_rejects_same_name_unrelated_code(tmp_path):
    source = tmp_path / "sources/papers/demo.md"
    source.parent.mkdir(parents=True)
    source.write_text(f"- **通读：** 已完成\n- **代码：** 未开源，勿与 {REPO} 混淆\n")
    assert not detail_resources(
        tmp_path / ENTITY, {"original": "../../sources/papers/demo.md"}, "正文", tmp_path
    )


def test_standalone_lead_consolidates_paper_versions_but_retains_unique_context(tmp_path):
    intro = (
        f"[论文全文](https://arxiv.org/html/2406.09246v1) · "
        f"[PDF](https://arxiv.org/pdf/2406.09246v1) · [技术说明]({SITE})"
    )
    meta = {"arxiv": "2406.09246", "project": SITE}
    body = intro + "\n\n## 一句话定义\n正文"
    actual = with_resource_links(tmp_path / ENTITY, meta, body, tmp_path)
    assert actual == f"{PREFIX} [项目主页]({SITE}) · [arXiv]({PAPER})\n\n## 一句话定义\n正文"
    annotated = body.replace(intro, intro + "（版本说明）")
    assert with_resource_links(tmp_path / ENTITY, meta, annotated, tmp_path).endswith(annotated)
    extra = "[补充阅读](https://lab.org/notes)"
    mixed = with_resource_links(
        tmp_path / ENTITY, meta, body.replace(intro, intro + " · " + extra), tmp_path
    )
    assert mixed.count(SITE) == 1 and mixed.endswith(extra + "\n\n## 一句话定义\n正文")


def test_model_card_and_dataset_in_a_standalone_row(tmp_path):
    model = "https://huggingface.co/openvla/openvla-7b"
    dataset = "https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset"
    intro = f"[官方模型卡与权重]({model}) · [官方介绍]({SITE}) · [数据卡]({dataset})"
    body = with_resource_links(tmp_path / ENTITY, {"project": model}, intro + "\n\n正文", tmp_path)
    assert (
        body == f"{PREFIX} [项目主页]({SITE}) · [数据集]({dataset}) · [模型权重]({model})\n\n正文"
    )


def test_model_snapshot_in_archive_does_not_duplicate_model_homepage(tmp_path):
    source = tmp_path / "sources/sites/paper-demo.md"
    source.parent.mkdir(parents=True)
    model = "https://huggingface.co/openvla/openvla-7b"
    source.write_text(f"- **通读：** 已完成\n- **项目页：** <{model}/tree/main>\n")
    meta = {"project": model, "code": model, "original": "../../sources/sites/paper-demo.md"}
    assert detail_resources(tmp_path / ENTITY, meta, "正文", tmp_path) == [("模型权重", model)]


def test_official_benchmark_is_grouped_with_a_standalone_row(tmp_path):
    doc = "https://hindsight.ai/oss/"
    repo = "https://github.com/hindsightai/hindsight"
    benchmark = "https://benchmarks.hindsight.ai/"
    body = (
        f"[官方仓库]({repo}) · [文档]({doc}) · "
        f"[技术报告](https://arxiv.org/abs/2512.12818v1) · [官方评测]({benchmark})\n\n正文"
    )
    rendered = with_resource_links(
        tmp_path / ENTITY, {"arxiv": "2512.12818", "code": repo}, body, tmp_path
    )
    assert rendered == (
        f"{PREFIX} [arXiv](https://arxiv.org/abs/2512.12818) · [GitHub]({repo}) · "
        f"[官方文档]({doc}) · [官方评测]({benchmark})\n\n正文"
    )
