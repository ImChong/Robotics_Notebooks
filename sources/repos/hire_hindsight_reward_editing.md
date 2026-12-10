# HiRE 官方仓库

> 来源归档（repo）

- **标题：** HiRE: Hindsight Reward Editing for Policy Finetuning
- **类型：** repo
- **链接：** <https://github.com/HiRE-Project/HiRE>
- **核对快照：** [`302e315`](https://github.com/HiRE-Project/HiRE/tree/302e315614eb02b30bc01026064d958d50f6a764)
- **arXiv：** <https://arxiv.org/abs/2609.27068>
- **入库日期：** 2026-10-18
- **核对范围：** `README.md`、`scripts/run.py`、`src/hire/{encoders/vision.py,potential.py,shaping.py,buffers/fifo.py}`、`backends/dice_rl/src/hire_dice_rl/{runner.py,integration/reward.py,agent/finetune/train_distill_residual_flow_img_agent.py}`。
- **通读：** 已完成
- **一句话说明：** 用成功与失败轨迹对照压低看似接近目标却会失败状态的势函数，给残差 RL 策略微调提供对比式 PBRS 奖励塑形。
- **沉淀到 wiki：** [`wiki/entities/paper-hire-hindsight-reward-editing.md`](../../wiki/entities/paper-hire-hindsight-reward-editing.md)

## 开源状态

- **已开源**：完整公开核心奖励库 `src/hire/`（视觉相似度编码、`smooth_max` / `contrastive_score` 势函数与 `potential_difference` PBRS 计算）、DICE-RL 后端适配器 `HiRERewardAdapter`、Hydra 配置与预训练/微调脚本。
