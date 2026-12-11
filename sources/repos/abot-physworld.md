# ABot-PhysWorld

> 来源归档（国内具身开源全景）

- **标题：** ABot-PhysWorld
- **类型：** repo
- **机构：** 阿里巴巴
- **链接：** https://github.com/amap-cvlab/ABot-PhysWorld
- **分类：** 世界模型
- **入库日期：** 2026-09-06
- **一句话说明：** 阿里巴巴 开源项目 ABot-PhysWorld（世界模型），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md`](../../wiki/entities/paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md)

## 开源状态

- **部分开源（2026-12-11 复核 `@ 7d47080`）：** 仓库已公开 14B Wan2.1 SFT / LoRA DPO / VACE A2V 训练与推理脚本（`inference/inference.py`、`inference/inference_a2v.py`、`training/run_train_a2v.sh`）以及 `EZS-Bench/evaluate_ezsbench.py` 与 ModelScope 数据集；ModelScope / HF（`acvlab/ABot-PhysWorld`）提供主 I2V 权重 `abotpw_i2v_480p.safetensors`，但 `inference_a2v.py` 中 A2V DiT 与 VACE 权重的自动下载常量仍保留 `# placeholder` 注释；GitHub API 核查仓库根目录无 `LICENSE` 文件。

## 对 wiki 的映射

- [wiki/entities/paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md](../../wiki/entities/paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md)
