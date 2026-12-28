# Zhangyr2022/StateWorldModel

- **仓库：** https://github.com/Zhangyr2022/StateWorldModel
- **论文：** [arXiv:2610.26811](https://arxiv.org/abs/2610.26811)（[本地归档](../papers/state-world-models-arxiv-2610-26811.md)）
- **项目页：** [state-world-models.md](../sites/state-world-models.md)
- **许可证：** Apache-2.0
- **核查日期：** 2026-12-28（`pushed_at`: 2026-10-24，29 stars）
- **核心目录与入口（已核实 README 与源码）：**
  - `agentic_game/` — Stateful Harness 运行时、20 个 JSON skin 游戏、Gradio UI、`run_demo.py`、`run_ui.py`、`evaluation/run_cases.py`（支持 `--stage all|headless|render|judge|report` 与 `--ref2va` / `--renderer fake` / `--judge heuristic`）。
  - `worldstate_bench/` — WorldState-Bench 数据下载（`download_data.py`）、基线 prompt 编译与评测 `evaluation/run_eval.py`、基准重建 `generation/run.py`。
  - `h3-a800/` — 冻结 MiniMax-H3 渲染服务（`run.sh`、FastH3 4-step LoRA / ref2v LoRA）。
  - `spatial_proxy/box2clay/` — 面向 WBench 外部评测的白模空间预览管线。
- **数据集：** [Hugging Face: Louis0411/StateWorldModel](https://huggingface.co/datasets/Louis0411/StateWorldModel) · ModelScope 镜像。
- **开源状态：** **已开源（可运行）**。游戏逻辑、CPU 干跑（`--renderer fake`）与单测无需 GPU；真实渲染需 4–8×80GB GPU。
