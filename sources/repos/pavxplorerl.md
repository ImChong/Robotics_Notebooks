# Social-AI-Studio/PAVXploreRL

- **仓库：** https://github.com/Social-AI-Studio/PAVXploreRL
- **论文：** [arXiv:2607.16602](https://arxiv.org/abs/2607.16602)（[本地归档](../papers/pavxplorerl-arxiv-2607-16602.md)）
- **许可证：** 未见 LICENSE 文件（`lic=None`）
- **核查日期：** 2026-12-28（`pushed_at`: 2026-10-06，4 stars）
- **核心目录与入口（已核实 README 与源码）：**
  - `scripts/train.sh` — `torchrun train/training.py --deepspeed configs/zero1.json --config configs/agibot.yaml`（SFT 预训练入口）。
  - `scripts/train_rl.sh` — `torchrun train/training.py --config configs/agibot_rl.yaml --reward_config vjepa2/configs/train/vitg16/agibot-256px-8f.yaml`（RL 后训练入口）。
  - `inference/inference_videos.py`、`inference/evaluate_inference_videos.py` — 9.6 s 自回归推理与 PSNR/SSIM/LPIPS/EPE/COS/VJEPA 评测。
  - `inference/coefficient_selection_step1.py` / `step2.py` — 12 类合成失真视频上的奖励系数自动筛选。
  - `vjepa2/` — 定制动作条件 VJEPA-2 奖励模型训练（`bash ./scripts/train.sh`）。
  - 演示子集：Hugging Face `Wehere/PAVXploreRL_Agibot_Subset`。
- **开源状态：** **已开源（可运行）**。注意仓库内未附 LICENSE 文件，商用/再分发前须确认许可。
