# Go-WAM/GoWAM

- **仓库：** https://github.com/Go-WAM/GoWAM
- **论文：** [arXiv:2612.28160](https://arxiv.org/abs/2612.28160)（[本地归档](../papers/gowam-arxiv-2612-28160.md)）
- **项目页：** [gowam.md](../sites/gowam.md)
- **权重：** [Hugging Face: WhitemainJoey/GoWAM](https://huggingface.co/WhitemainJoey/GoWAM)
- **许可证：** README 徽标声明 MIT（GitHub API 自动检测为 `NOASSERTION`）
- **核查日期：** 2026-12-28（`pushed_at`: 2026-12-24，1 star）
- **核心目录与入口（已核实 README 与 `training/scripts/train.py`）：**
  - `src/fastwam/` — LIBERO-Plus 推理模型；`training/` — LIBERO-Plus 训练（Hydra 入口 `training/scripts/train.py` 调用 `fastwam.runtime.run_training(cfg)`，8 GPU accelerate+DeepSpeed ZeRO-1）。
  - `robodojo/` — RoboDojo 训练/适配器（32 GPU 多机，含 `robodojo/install_policy.py`）。
  - `scripts/` — `download_models.py`、`evaluate.py`（LIBERO-Plus smoke/full 10,030 任务）、`evaluate_robodojo.py`、`verify_results.py`、`verify_robodojo_results.py`。
- **开源状态：** **已开源（可运行）**。需另行下载 Wan2.2-TI2V-5B VAE/文本编码器与 Wan2.1 tokenizer。
