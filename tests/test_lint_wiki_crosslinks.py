"""Parametrized crosslink lint checks across all six vertical hub rules."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import lint_wiki as lw
import pytest

CROSSLINK_SPECS: list[
    tuple[
        str,
        Callable[[list[Path], dict[str, Any]], None],
        tuple[str, ...],
        str,
        str,
        str,
        str,
        str,
        str,
        str,
        str,
    ]
] = [
    (
        "physics_concept_crosslink",
        lw._check_physics_concept_crosslink,
        ("concepts", "formalizations"),
        "concepts",
        "sim2real-contact.md",
        "[dynamics, contact]",
        "../queries/simulation-physics-fidelity.md",
        "concepts/centroidal-dynamics.md",
        "[dynamics, locomotion, mpc]",
        "formalizations/articulated-body-algorithms.md",
        "simulation-physics-fidelity.md",
    ),
    (
        "contact_control_crosslink",
        lw._check_contact_control_crosslink,
        ("concepts",),
        "concepts",
        "variable-impedance.md",
        "[control, impedance-control, force-control]",
        "../queries/contact-wrench-closed-loop.md",
        "concepts/contact-rich-manipulation.md",
        "[manipulation, contact, force-control]",
        "concepts/tactile-sensing.md",
        "contact-wrench-closed-loop.md",
    ),
    (
        "embodied_fm_crosslink",
        lw._check_embodied_fm_crosslink,
        ("concepts", "comparisons"),
        "concepts",
        "embodied-fm-latency-generalization-tradeoff.md",
        "[vla, world-model, control]",
        "../queries/embodied-fm-taxonomy-loop.md",
        "concepts/world-action-models.md",
        "[world-model, vla, generative]",
        "comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md",
        "embodied-fm-taxonomy-loop.md",
    ),
    (
        "eval_benchmark_crosslink",
        lw._check_eval_benchmark_crosslink,
        ("entities", "comparisons", "concepts"),
        "entities",
        "robo-bench.md",
        "[benchmark, mllm, evaluation]",
        "../queries/embodied-eval-benchmark-selection-loop.md",
        "entities/ewmbench.md",
        "[benchmark, world-model, evaluation]",
        "comparisons/embodied-benchmark-family-compare.md",
        "embodied-eval-benchmark-selection-loop.md",
    ),
    (
        "actuator_drive_chain_crosslink",
        lw._check_actuator_drive_chain_crosslink,
        ("entities", "comparisons", "concepts"),
        "entities",
        "simplefoc.md",
        "[foc, driver, open-source]",
        "../queries/actuator-drive-chain-selection-loop.md",
        "entities/kicad.md",
        "[eda, pcb, open-source]",
        "comparisons/kicad-vs-altium.md",
        "actuator-drive-chain-selection-loop.md",
    ),
    (
        "perception_stack_crosslink",
        lw._check_perception_stack_crosslink,
        ("entities", "comparisons", "concepts", "methods"),
        "entities",
        "ultralytics.md",
        "[tooling, object-detection, perception]",
        "../queries/robot-perception-stack-selection-loop.md",
        "entities/rf-detr.md",
        "[object-detection, instance-segmentation, real-time]",
        "comparisons/yolo-vs-detr.md",
        "robot-perception-stack-selection-loop.md",
    ),
]


def _setup_wiki(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dirs: tuple[str, ...]) -> Path:
    monkeypatch.setattr(lw, "REPO_ROOT", tmp_path)
    wiki = tmp_path / "wiki"
    for d in set(dirs) | {"concepts", "entities"}:
        (wiki / d).mkdir(parents=True, exist_ok=True)
    return wiki


def _run(
    checker: Callable[[list[Path], dict[str, Any]], None], pages: list[Path]
) -> dict[str, Any]:
    results = lw._empty_results()
    checker(pages, results)
    return results


@pytest.mark.parametrize(
    "key,checker,dirs,pass_dir,pass_name,pass_tags,hub_link,flag1_rel,flag1_tags,flag2_rel,hub_self_name",
    CROSSLINK_SPECS,
    ids=[spec[0] for spec in CROSSLINK_SPECS],
)
def test_crosslink_core_scenarios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    checker: Callable[[list[Path], dict[str, Any]], None],
    dirs: tuple[str, ...],
    pass_dir: str,
    pass_name: str,
    pass_tags: str,
    hub_link: str,
    flag1_rel: str,
    flag1_tags: str,
    flag2_rel: str,
    hub_self_name: str,
) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch, dirs)

    # 1. With hub backlink -> passes
    p_ok = wiki / pass_dir / pass_name
    p_ok.write_text(
        f"---\ntype: {pass_dir.rstrip('s')}\ntags: {pass_tags}\n---\n见 [枢纽]({hub_link})。\n",
        encoding="utf-8",
    )
    assert _run(checker, [p_ok])[key] == []

    # 2. Inline tag without hub -> flagged
    p_bad1 = wiki / flag1_rel
    p_bad1.write_text(
        f"---\ntype: concept\ntags: {flag1_tags}\n---\n未回链枢纽。\n",
        encoding="utf-8",
    )
    assert _run(checker, [p_bad1])[key] == [f"wiki/{flag1_rel}"]

    # 3. Secondary page without hub -> flagged
    p_bad2 = wiki / flag2_rel
    p_bad2.write_text(
        f"---\ntype: comparison\ntags: {flag1_tags}\n---\n未回链枢纽。\n",
        encoding="utf-8",
    )
    assert _run(checker, [p_bad2])[key] == [f"wiki/{flag2_rel}"]

    # 4. Unrelated tags -> ignored
    p_ign = wiki / pass_dir / "diffusion-policy.md"
    p_ign.write_text(
        "---\ntype: concept\ntags: [imitation-learning, generative]\n---\n无关内容。\n",
        encoding="utf-8",
    )
    assert _run(checker, [p_ign])[key] == []

    # 5. Hub page itself exempt from self-backlink
    p_hub = wiki / "concepts" / hub_self_name
    p_hub.write_text(
        f"---\ntype: concept\ntags: {pass_tags}\n---\n枢纽页自身无需自链。\n",
        encoding="utf-8",
    )
    assert _run(checker, [p_hub])[key] == []

    # 6. Info-only key does not contribute to failing total
    res = lw._empty_results()
    res[key].append(f"wiki/{flag1_rel}")
    assert lw._failing_total(res) == 0
    assert lw._info_total(res) == 1


@pytest.mark.parametrize(
    "key,checker,subpath,tags,hub_rel",
    [
        (
            "contact_control_crosslink",
            lw._check_contact_control_crosslink,
            "concepts/impedance.md",
            "[control, manipulation, force-control]",
            "../overview/hub-contact-force-control.md",
        ),
        (
            "embodied_fm_crosslink",
            lw._check_embodied_fm_crosslink,
            "concepts/unified-multimodal-tokens.md",
            "[vlx, multimodal]",
            "../overview/hub-embodied-foundation-model.md",
        ),
        (
            "eval_benchmark_crosslink",
            lw._check_eval_benchmark_crosslink,
            "entities/esi-bench.md",
            "[benchmark, evaluation]",
            "../overview/hub-embodied-eval-benchmark.md",
        ),
        (
            "actuator_drive_chain_crosslink",
            lw._check_actuator_drive_chain_crosslink,
            "entities/altium-designer.md",
            "[eda, pcb]",
            "../overview/hub-actuator-drive-chain.md",
        ),
        (
            "perception_stack_crosslink",
            lw._check_perception_stack_crosslink,
            "entities/paper-segment-anything.md",
            "[foundation-model, segmentation]",
            "../overview/hub-perception-stack.md",
        ),
    ],
)
def test_topic_hub_backlink_also_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    checker: Callable[[list[Path], dict[str, Any]], None],
    subpath: str,
    tags: str,
    hub_rel: str,
) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch, ("concepts", "entities"))
    page = wiki / subpath
    page.write_text(
        f"---\ntype: concept\ntags: {tags}\n---\n见 [纵深]({hub_rel})。\n",
        encoding="utf-8",
    )
    assert _run(checker, [page])[key] == []


@pytest.mark.parametrize(
    "key,checker,subpath,list_tags",
    [
        (
            "physics_concept_crosslink",
            lw._check_physics_concept_crosslink,
            "formalizations/aba.md",
            ["dynamics", "aba"],
        ),
        (
            "contact_control_crosslink",
            lw._check_contact_control_crosslink,
            "concepts/tactile.md",
            ["perception", "tactile-sensing"],
        ),
        (
            "embodied_fm_crosslink",
            lw._check_embodied_fm_crosslink,
            "concepts/vln.md",
            ["navigation", "vln-policy"],
        ),
        (
            "eval_benchmark_crosslink",
            lw._check_eval_benchmark_crosslink,
            "entities/paper-eval.md",
            ["policy", "policy-evaluation"],
        ),
        (
            "actuator_drive_chain_crosslink",
            lw._check_actuator_drive_chain_crosslink,
            "entities/bam.md",
            ["modeling", "actuator-network"],
        ),
        (
            "perception_stack_crosslink",
            lw._check_perception_stack_crosslink,
            "entities/findanything.md",
            ["project", "semantic-mapping"],
        ),
    ],
)
def test_list_style_tags_flagged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    checker: Callable[[list[Path], dict[str, Any]], None],
    subpath: str,
    list_tags: list[str],
) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch, ("concepts", "entities", "formalizations"))
    page = wiki / subpath
    tag_yaml = "\n".join(f"  - {t}" for t in list_tags)
    page.write_text(f"---\ntype: concept\ntags:\n{tag_yaml}\n---\n未回链。\n", encoding="utf-8")
    assert _run(checker, [page])[key] == [f"wiki/{subpath}"]


@pytest.mark.parametrize(
    ("tag_field", "expected"),
    [
        pytest.param("tags: [robotics, curriculum, manipulation]", [], id="general-curriculum"),
        pytest.param(
            "tags: [robotics, curriculum, manipulation, contact]",
            ["wiki/concepts/course-concept.md"],
            id="contact-curriculum",
        ),
        pytest.param(
            "tags: [force-control]", ["wiki/concepts/course-concept.md"], id="force-control-inline"
        ),
        pytest.param(
            "tags:\n  - force-control",
            ["wiki/concepts/course-concept.md"],
            id="force-control-list",
        ),
    ],
)
def test_contact_control_crosslink_requires_specific_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tag_field: str, expected: list[str]
) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch, ("concepts",))
    page = wiki / "concepts" / "course-concept.md"
    page.write_text(f"---\ntype: concept\n{tag_field}\n---\n未回链。\n", encoding="utf-8")

    results = _run(lw._check_contact_control_crosslink, [page])
    assert results["contact_control_crosslink"] == expected


@pytest.mark.parametrize(
    "domain, offline_tag, robotics_tag",
    [
        ("ai-for-science", "wet-lab", "robotic-lab"),
        ("eeg", "bci", "humanoid-control"),
    ],
)
def test_eval_benchmark_checks_robotics_use_in_other_domains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    domain: str,
    offline_tag: str,
    robotics_tag: str,
) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch, ("entities",))
    offline = wiki / "entities" / "offline-benchmark.md"
    offline.write_text(
        f"---\ntype: entity\ntags: [benchmark, {domain}, {offline_tag}]\n---\n离线基准评测。\n",
        encoding="utf-8",
    )
    robotics = wiki / "entities" / "robotics-benchmark.md"
    robotics.write_text(
        f"---\ntype: entity\ntags:\n  - benchmark\n  - {domain}\n"
        f"  - {robotics_tag}\n---\n机器人任务评测，尚缺具身枢纽。\n",
        encoding="utf-8",
    )
    results = _run(lw._check_eval_benchmark_crosslink, [offline, robotics])
    assert results["eval_benchmark_crosslink"] == ["wiki/entities/robotics-benchmark.md"]


def test_eval_benchmark_non_embodied_llm_cad_exempt_while_embodied_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch, ("entities",))
    llm_eval = wiki / "entities" / "paper-ultrabert.md"
    llm_eval.write_text(
        "---\ntype: entity\ntags: [paper, language-model, evaluation]\n"
        "---\n纯语言编码器分类与检索评测。\n",
        encoding="utf-8",
    )
    cad_bench = wiki / "entities" / "paper-3d-coding-survey.md"
    cad_bench.write_text(
        "---\ntype: entity\ntags: [paper, survey, cad, simulation, benchmark]\n"
        "---\n程序化 CAD 几何生成基准综述。\n",
        encoding="utf-8",
    )
    auto_res = wiki / "entities" / "paper-rsi-compass.md"
    auto_res.write_text(
        "---\ntype: entity\ntags: [paper, benchmarks, ai-auto-research]\n---\n递归自我改进基准。\n",
        encoding="utf-8",
    )
    game_auto = wiki / "entities" / "game-autoresearch-bench.md"
    game_auto.write_text(
        "---\ntype: entity\ntags: [repo, benchmark, reinforcement-learning, autoresearch]\n"
        "---\n游戏策略自动研究基准。\n",
        encoding="utf-8",
    )
    embodied_auto = wiki / "entities" / "robot-autoresearch-bench.md"
    embodied_auto.write_text(
        "---\ntype: entity\ntags: [repo, benchmark, autoresearch, manipulation]\n"
        "---\n具身操作策略自动研究基准，尚缺具身枢纽。\n",
        encoding="utf-8",
    )
    embodied_llm = wiki / "entities" / "paper-embodied-llm-eval.md"
    embodied_llm.write_text(
        "---\ntype: entity\ntags: [paper, language-model, embodied-ai, evaluation]\n"
        "---\n具身多模态大模型评测，尚缺具身枢纽。\n",
        encoding="utf-8",
    )
    results = _run(
        lw._check_eval_benchmark_crosslink,
        [llm_eval, cad_bench, auto_res, game_auto, embodied_auto, embodied_llm],
    )
    assert results["eval_benchmark_crosslink"] == [
        "wiki/entities/robot-autoresearch-bench.md",
        "wiki/entities/paper-embodied-llm-eval.md",
    ]


def test_actuator_substring_lookalike_and_focal_loss_exempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch, ("concepts", "entities"))
    lookalikes = {
        "concepts/impedance-control.md": "[impedance-control, force-control]",
        "concepts/lip-zmp.md": "[locomotion, bipedal]",
        "concepts/humanoid-rubber-man-analogy.md": "[humanoid, pedagogy]",
        "entities/paper-xrobotoolkit.md": "[teleop, bytedance]",
        "entities/retinanet.md": "[object-detection, focal-loss, one-stage]",
    }
    pages = []
    for rel, tags in lookalikes.items():
        page = wiki / rel
        page.write_text(f"---\ntype: concept\ntags: {tags}\n---\n未回链。\n", encoding="utf-8")
        pages.append(page)
    results = _run(lw._check_actuator_drive_chain_crosslink, pages)
    assert results["actuator_drive_chain_crosslink"] == []

    p1 = wiki / "concepts" / "field-oriented-control.md"
    p1.write_text("---\ntype: concept\ntags: [actuators, motor]\n---\n未回链。\n", encoding="utf-8")
    p2 = wiki / "entities" / "some-driver.md"
    p2.write_text("---\ntype: entity\ntags: [foc-driver]\n---\n未回链。\n", encoding="utf-8")
    flagged = _run(lw._check_actuator_drive_chain_crosslink, [p1, p2])
    assert sorted(flagged["actuator_drive_chain_crosslink"]) == [
        "wiki/concepts/field-oriented-control.md",
        "wiki/entities/some-driver.md",
    ]


def test_perception_stack_method_and_lookalike_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch, ("concepts", "entities", "methods"))
    m_page = wiki / "methods" / "object-detection.md"
    m_page.write_text(
        "---\ntype: method\ntags: [object-detection, computer-vision]\n---\n未回链。\n",
        encoding="utf-8",
    )
    assert _run(lw._check_perception_stack_crosslink, [m_page])["perception_stack_crosslink"] == [
        "wiki/methods/object-detection.md"
    ]

    p_ign = wiki / "concepts" / "imitation-learning.md"
    p_ign.write_text(
        "---\ntype: concept\ntags: [imitation-learning, behavior-cloning]\n---\n正文。\n",
        encoding="utf-8",
    )
    p_rec = wiki / "concepts" / "reception-desk.md"
    p_rec.write_text("---\ntype: concept\ntags: [reception, ui]\n---\n正文。\n", encoding="utf-8")
    assert (
        _run(lw._check_perception_stack_crosslink, [p_ign, p_rec])["perception_stack_crosslink"]
        == []
    )

    p_sam = wiki / "entities" / "sam.md"
    p_sam.write_text(
        "---\ntype: entity\ntags: [promptable-segmentation, sam]\n---\n正文。\n", encoding="utf-8"
    )
    p_det = wiki / "entities" / "some-detector.md"
    p_det.write_text("---\ntype: entity\ntags: [detections]\n---\n正文。\n", encoding="utf-8")
    assert sorted(
        _run(lw._check_perception_stack_crosslink, [p_sam, p_det])["perception_stack_crosslink"]
    ) == [
        "wiki/entities/sam.md",
        "wiki/entities/some-detector.md",
    ]
