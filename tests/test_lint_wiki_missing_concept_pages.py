"""Tests for V24 lint check: 缺页概念巡检（missing concept page，信息型）。"""

from __future__ import annotations

from pathlib import Path

import lint_wiki as lw
import pytest


def test_exec_and_existing_rtc_mechanism_do_not_require_new_pages(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(
            wiki,
            f"p{i}.md",
            "用 `exec` 执行脚本；异步 **RTC** 见动作块方法；新概念 **NewControl**。",
        )
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    records = _run(pages)["missing_concept_pages"]
    assert len(records) == 1
    assert "NewControl" in records[0]


def test_completion_labels_preserve_genuine_missing_concept(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(
            wiki,
            f"p{i}.md",
            "节点状态 `complete`；默认 demo 场景 `complete`；档位 **Complete**；"
            "真正待解释的概念 **NewControl**。",
        )
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    records = _run(pages)["missing_concept_pages"]
    assert len(records) == 1
    assert "NewControl" in records[0]


def _setup_wiki(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(lw, "REPO_ROOT", tmp_path)
    wiki = tmp_path / "wiki" / "concepts"
    wiki.mkdir(parents=True)
    return wiki


def _page(wiki: Path, name: str, body: str) -> Path:
    page = wiki / name
    page.write_text(f"---\ntype: concept\n---\n\n{body}\n", encoding="utf-8")
    return page


def _run(pages: list[Path]) -> dict:
    results = lw._empty_results()
    lw._check_missing_concept_pages(pages, results)
    return results


def test_term_flagged_when_referenced_by_enough_pages(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", f"本页讨论 **GRPO** 优化方法第 {i} 段。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    assert any("GRPO" in rec for rec in results["missing_concept_pages"])


def test_term_not_flagged_below_threshold(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "提及 **GRPO** 一次。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES - 1)
    ]
    results = _run(pages)
    assert results["missing_concept_pages"] == []


def test_term_with_existing_page_not_flagged(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    # 已有独立页 grpo.md → 即便多页引用也不应建议新建
    pages = [_page(wiki, "grpo.md", "GRPO 概念页。")]
    pages += [
        _page(wiki, f"p{i}.md", "引用 **GRPO**。") for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    assert results["missing_concept_pages"] == []


def test_stopwords_and_paths_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "frontmatter 字段 **type** 与路径 `wiki/concepts/x.md`。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # type 是停用词；含 '/' 与 '.md' 的路径不符合单 token 词形 → 均不入候选
    assert results["missing_concept_pages"] == []


def test_toolchain_stopword_printf_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "控制环里禁止 `printf` 阻塞 I/O。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # printf 是 C 标准库打印调用（实时环反例），非可成页的机器人概念
    assert results["missing_concept_pages"] == []


def test_runtime_command_and_topic_stopwords_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(
            wiki,
            f"p{i}.md",
            "运行时枚举 `STOP`，ROS 话题 `scan`，流式原语 **Scan**，命令 `verify`，验收阶段 **Verify**。",
        )
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    assert results["missing_concept_pages"] == []


def test_frontmatter_key_stopword_code_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "官方入口见 frontmatter `code` / 项目页。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # code 是 frontmatter 来源键（仓库入口指针），非可成页的机器人概念
    assert results["missing_concept_pages"] == []


def test_frontmatter_key_stopword_venue_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "| **Venue** | ECCV 2026 |")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # Venue 是核心信息表的发表信息行标签（同 frontmatter venue 来源键），非机器人概念
    assert results["missing_concept_pages"] == []


def test_infra_and_framework_stopwords_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(
            wiki, f"p{i}.md", "代码见 **GitHub**；| **Agent** | 训练模块 |；用 `skills` CLI 安装。"
        )
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # GitHub 是托管平台、Agent 是框架表格行标签/类名族、skills 是 CLI 名与泛指复数，均非概念
    assert results["missing_concept_pages"] == []


def test_covered_elsewhere_libero_plus_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "扰动增强 **LIBERO-Plus** 零样本 85.1%。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # LIBERO-Plus 是 LIBERO 的扰动增强套件，已由 entities/libero-benchmark.md 专节覆盖
    assert results["missing_concept_pages"] == []


def test_covered_elsewhere_joint_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "MuJoCo 在 **joint** 上提供 `armature` 属性。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # joint 的关节属性 / WAM Joint 族两义已由 URDF、world-action-models 等页覆盖
    assert results["missing_concept_pages"] == []


def test_covered_elsewhere_reset_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "Gym 风格 `reset` / `step` 接口。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # reset 是环境/策略 API 的方法名（episode 复位），已由 entities/gymnasium.md 释义
    assert results["missing_concept_pages"] == []


def test_covered_elsewhere_rgbd_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "输入为 **RGB-D** 观测。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # RGB-D 是传感模态标签，已由六种空间表征 / 三维坐标变换等页覆盖
    assert results["missing_concept_pages"] == []


def test_covered_elsewhere_env_ids_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "从 `CartPole-v1` 跨到 `Isaac-Cartpole-v0`。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # 两者都是环境注册 id，同一 cart-pole 概念已由 concepts/cartpole.md 覆盖
    assert results["missing_concept_pages"] == []


def test_covered_elsewhere_onpolicyrunner_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "rsl_rl 的循环入口叫 `OnPolicyRunner`。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # 具体实现的类名，本体是 concepts/rl-runner.md 的 on-policy Runner 抽象
    assert results["missing_concept_pages"] == []


def test_covered_elsewhere_base_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "TITA 对 `base` 接触直接 terminate。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # base 的基座连杆 / 权重档名 / 消融条件名三义已由 URDF、浮动基座等页覆盖
    assert results["missing_concept_pages"] == []


def test_covered_elsewhere_critic_ignored(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "非对称 AC 里 **Critic** 读特权状态。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    # Critic 是 Actor–Critic 的价值网络半边，已由 methods/reinforcement-learning.md、
    # concepts/privileged-training.md 与 formalizations/gae.md 等页覆盖
    assert results["missing_concept_pages"] == []


def test_case_insensitive_merge(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    half = lw.MISSING_CONCEPT_PAGE_MIN_PAGES // 2 + 1
    pages = [_page(wiki, f"a{i}.md", "讨论 **ViT** 骨干。") for i in range(half)]
    pages += [_page(wiki, f"b{i}.md", "讨论 `vit` 骨干。") for i in range(half)]
    results = _run(pages)
    # 大小写应归并到同一术语计数，达到阈值后被标记一次
    hits = [r for r in results["missing_concept_pages"] if "vit" in r.lower()]
    assert len(hits) == 1


def test_atlas_entity_homonyms_do_not_mask_missing_mechanism(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    meanings = [
        "Boston Dynamics 的 **Atlas** 人形机器人。",
        "World Labs 的 **Atlas** 世界模型。",
        "**ATLAS** Agentic Harness。",
        "人体自由度图谱的 **Atlas**。",
    ]
    pages = [
        _page(wiki, f"p{i}.md", meanings[i % len(meanings)] + "新机制 **NewControl**。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    records = _run(pages)["missing_concept_pages"]
    assert len(records) == 1
    assert "NewControl" in records[0]


@pytest.mark.parametrize(
    "body",
    [
        "从 **AMASS** 获取人体动作。",
        "选择 **OSQP** 求解后端。",
        "经 **ZeroMQ** 传输观测。",
        "通过 **DYNAMIXEL** SDK 控制舵机。",
        "保持 **IsaacGym** 的观测顺序。",
        "用 **LSTM** 递推历史状态。",
        "由 **qpOASES** 热启动求解 QP。",
        "在 **RoboCasa365** 上评测。",
        "动作输出采用 **SMPL-H** 表征。",
        "调用 **FoundationPose** 跟踪位姿。",
        "读取 `Config` 对象。",
        "指定硬件 `target`。",
        "选择 `full` 安装档位。",
        "切换到 `real` 设备模式。",
        "许可证字段为 `other`。",
        "运行 `serve` 子命令。",
        "使用 `torchrun` 启动训练。",
        "核对 `v2` 资料版本。",
        "安装 `numpy` 包。",
        "编译 `flash-attn` 依赖。",
        "选择 **Ground** 数据子集。",
        "加载 `Motion` 数据结构。",
        "启用 `simulation` 预览后端。",
        "调用 `connect` 建立连接。",
        "运行 `doctor` 诊断环境。",
        "读取 **Metadata** 索引文件。",
        "优化末端 **Pose** 误差。",
        "Science Robotics **Review** 综述。",
        "先用 `sync` 模式验证通信。",
        "执行 **Navigation** 导航任务。",
        "输出二值 **Noul** / `noul` 决策。",
        "指定 `--policy` 为 `pi05`。",
        "基于 **Qwen3-VL-4B** 底座微调。",
        "使用 `Qwen3-VL-4B-Instruct` 视觉语言骨干。",
        "启用 `async` 异步推理模式。",
        "检查环境返回的 `done` / `DONE` 信号。",
        "消费 **live** 遥测运动流。",
        "切到上游 `master` 分支复现。",
        "输出层接 `tanh` 挤压动作边界。",
        "权重与评测脚本标为 **TODO**。",
        "离线 **BC** 监督基线。",
        "采集 **DIGIT** 触觉并对比 **Digit** 人形。",
        "配置 `fastwam` 策略后端。",
        "通过 **MCP** 连接只读遥测服务。",
        "对比 **NaVILA** 导航策略。",
        "低层关节使用 **PD** 位置跟踪。",
        "基于 **PyTorch** 原生推理后端。",
        "设计 **Reward** 稀疏与塑形项。",
        "调小关节 `stiffness` 与阻尼增益。",
        "在 **BEHAVIOR-1K** 长程家务基准上评测。",
        "接入 `starVLA` 统一代码框架基线。",
        "在 Unitree **H1** 与 `hand` 相机键上评测 **SR**。",
        "使用 **GPT-4o** 规划 `pick` / `place` / `open` / `Close` 与 **Average** 基线。",
        "在 `robosuite` 的 `Lift` 任务上比较 **IK**、`mIoU` 与 **AdaLN**。",
        "在 Unitree **A1** 上验证假设 **A1**，并用 `read` 命令读取 `a1`，同时配置 `solimp`。",
        "采用 `BSD-3-Clause` 许可，在 **ANYmal** 上测试 **Simple** 地形、`mixed` 模式并用 `bpy` 导出网格。",
        "编译 MJCF 为 `mjModel` 并通过 `viewer` 检查可视化模型。",
        (
            "从 **awesome-physical-ai** 与 **awesome-affordance-learning** 索引出发，"
            "在 Isaac Lab 中用 `AppLauncher` 与 `ManagerBasedRLEnv` 启动仿真。"
        ),
        (
            "ROS 1 `catkin` 工程通过 `roscpp` 订阅 `odom` 并发布 `Twist` 指令，"
            "依赖 `opencv-python` 与 **mink** 求解，遵循 `GPLv3`（API 返回 `NOASSERTION`），"
            "由 `Makefile` 触发 `build` 且模块归入 **Controller**。"
        ),
        (
            "环境使用 `Gymnasium` / **RoboCasa** 与 `torch`、`onnxruntime`、`scipy`、`matplotlib`、`pandas`、`pygame`、`pybind11`、"
            "`pytest`、`roslaunch`、`Dockerfile`、`CPU`（`BSD` 许可，详见 `README` 与 `source`），"
            "运行 **Runner** / `AMPOnPolicyRunner` 在 **Go1** / **Go2** 上做 `localization` 与 `RGBD` 接入，经 `tf`、"
            "`Encoder`、`datasets`、`simulator`、`launch`、`test`、`finish`、`sample`、`query`、`Tools`、`service`、"
            "`xyzw`、`dt`、`floor`、`fps`、`delta`、`Analyze` 与 `torch` 完成。"
        ),
    ],
)
def test_existing_names_and_runtime_tokens_preserve_new_concept_signal(
    tmp_path, monkeypatch, body
) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", body + "待编译的机制 **NewControl**。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    records = _run(pages)["missing_concept_pages"]
    assert len(records) == 1
    assert "NewControl" in records[0]


def test_missing_concept_pages_is_info_only(tmp_path, monkeypatch) -> None:
    results = lw._empty_results()
    results["missing_concept_pages"].append("GRPO（被 6 个页面引用...）")
    assert lw._failing_total(results) == 0
    assert lw._info_total(results) == 1


def test_mano_concept_page_prevents_flagging(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [_page(wiki, "mano.md", "MANO 参数化人手网格模型。")]
    pages += [
        _page(wiki, f"p{i}.md", "手部输出使用 **MANO** 参数。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    assert results["missing_concept_pages"] == []


def test_google_org_name_ignored_as_covered_elsewhere(tmp_path, monkeypatch) -> None:
    wiki = _setup_wiki(tmp_path, monkeypatch)
    pages = [
        _page(wiki, f"p{i}.md", "仓库所有者 `google`（**Google** 工具生态）。")
        for i in range(lw.MISSING_CONCEPT_PAGE_MIN_PAGES)
    ]
    results = _run(pages)
    assert results["missing_concept_pages"] == []
