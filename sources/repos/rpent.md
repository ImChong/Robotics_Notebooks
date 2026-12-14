# RPent（Recursive Physical Agent / Harness VLA 官方实现）

> 来源归档

- **标题：** RPent — Agentic Infrastructure for the Physical World
- **类型：** repo
- **组织：** RLinf（与 [RLinf](rlinf.md) 训练系统同生态）
- **代码：** <https://github.com/RLinf/RPent>
- **文档：** <https://rpent.readthedocs.io/en/latest/>
- **论文：** <https://arxiv.org/abs/2607.08448>（Harness VLA）
- **项目页：** <https://harnessvla.github.io/>
- **HF：** <https://huggingface.co/RLinf>（含 `rlinf-pi05-libero-130-fullshot-sft` 等）
- **入库日期：** 2026-07-22
- **复核日期：** 2026-08-10
- **一句话说明：** Harness VLA 的官方 **agentic 运行时**：LLM planner（Claude Code / Codex / API）经 JSON 原语接口调用冻结 VLA（π₀.₅ 等）与解析控制器；默认栈对接 RLinf runtime + openpi + LIBERO-Pro。

## 开源状态（项目页 / README 核查 2026-08-10）

- **已开源：** Python 包 `rpent`（`rpent.cli.main:main`）、planner 模块（`claude_code` / `codex` / `api_loop`）、`rpent/tools` 原语工具包、`resources/libero/memory/` 任务记忆与结果样例、LIBERO-Pro / RoboCasa 安装与运行脚本；英文/中文文档与 HF 组织入口见上。
- **依赖栈：** `.[full]` = rlinf + openpi + libero-pro（含 SAM 3.0 on RLinf runtime）；需自备 Anthropic/OpenAI API key 与 π₀.₅ checkpoint（`liberopro-download-assets` 拉仿真资产）。
- **成熟度：** README 仍以 Harness VLA 为首发论文；Feature Matrix 中 Pi0.5 + LIBERO-PRO / Claude Code·Codex·Custom Planner 已勾选，RLDX-1 / RoboCasa / 真机 Franka·SO-101 / WAM·DreamZero 条目未勾选。
- **上游活跃：** GitHub `pushed_at` 2026-08-10（复核当日仍有推送）。

## 快速入口（对齐 README）

```bash
git clone https://github.com/RLinf/RPent rpent && cd rpent
pip install -e ".[full]"
export PI05_CHECKPOINT_PATH=/path/to/rlinf-pi05-libero-130-fullshot-sft
export LIBERO_TYPE=pro
rpent --suite libero_object_swap --task 2 --seed 0 \
  --planner api --model anthropic:claude-opus-4-8 --max-tokens 8192
```

RoboCasa：`bash scripts/setup_robocasa.sh` → `bash scripts/run_robocasa.sh <task> <gpu> <seed>`。

## 对 wiki 的映射

- [Harness VLA（论文实体）](../../wiki/entities/paper-harness-vla.md)
- [VLA 开源复现景观](../../wiki/overview/vla-open-source-repro-landscape-2025.md)
- [RLinf 训练系统归档](rlinf.md) — 底层 runtime / 权重生态，≠ 本 agent 仓

## 2026-11-15 发布与入口复核

已读取当日README全文与 `rpent/cli/main.py` 的初始化及 `planner.solve` 路径（仓树f2e6b1dc）。推荐按环境选extra并显式传 `--robot`，不再沿用上文2026-08的默认 `.[full]` 示例。RoboCasa/RoboTwin及Franka/DualFranka已在矩阵列支持；HF记忆、模型与底层运行环境各自版本要固定。论文v3成绩与当前Leaderboard的新模型/记忆配置分别保留；本次未运行这些后端。

## 2026-12-14：Lento 兼容分支复核

- [Lento 开发分支 76c81bb](https://github.com/RLinf/RPent/tree/76c81bbe18d6888b4a9801312a05cf4f0fc3e415)包含 `components/tools/lento`，以及 [Franka 云边启动和日志路径](https://github.com/RLinf/RPent/blob/76c81bbe18d6888b4a9801312a05cf4f0fc3e415/docs/source-en/rst_source/real_world_robots/franka_lento.rst)。这不是主分支所有旧复现实验的默认后端。
- 静态核查角色客户端配置、边缘机器人端和 GPU worker 的职责；未运行硬件或云服务。Lento 是另一份[技术报告](../papers/lento_1_technical_report_2026_12_14.md)。
