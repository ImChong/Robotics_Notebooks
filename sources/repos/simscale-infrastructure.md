# SimScale 仿真基础设施 | SimScale Simulation Infrastructure

- **原文：** [ARISE-Initiative/simscale，固定提交 5b9bdd7](https://github.com/ARISE-Initiative/simscale/tree/5b9bdd7aa4435de6e8d6eacaaad628f9c7420e52) · [许可证](https://github.com/ARISE-Initiative/simscale/blob/5b9bdd7aa4435de6e8d6eacaaad628f9c7420e52/LICENSE)（MIT）。
- **核对日期：** 2026-12-03。
- **范围：** README 的数据拆分及 Isaac Lab 版本说明；`scripts/mimic/annotate_demos.py`、`generate_dataset.py` 和 `scripts/eval/evaluate.py`；`simscale/evaluation/worker.py` 与 `yam_policy_wrapper.py` 的批处理和分槽重置。公开仓覆盖 YAM 仿真采集、回放渲染、标注、DexMimicGen 扩增和并行评估；未在此固定提交确认论文的两套完整智能体流水线、训练入口或学习策略权重已发布。
- **本地验证：** 官方放锅例程以 `--dry-run` 在 CPU 上识别锅和灶具的三组同编号资产（000000、000003、000004），逐对生成 worker 参数。没有启动 Isaac Sim，没有进行 rollout、训练或真机测试。
