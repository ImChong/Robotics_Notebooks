# TMRL（arXiv:2605.12236）

> 来源归档（paper）

- **标题：** TMRL: Diffusion Timestep-Modulated Pretraining Enables Exploration for Efficient Policy Finetuning
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2605.12236>
- **PDF：** <https://arxiv.org/pdf/2605.12236>
- **项目页：** https://weirdlabuw.github.io/tmrl
- **入库日期：** 2026-10-01
- **一句话说明：** BC 预训练后 RL 微调时，对输入加噪扩展可采样动作，微调阶段再调节探索幅度，少数据适应复杂真机操作。

## 开源状态

- **待核实**（步骤 2.5 核查，2026-10-01）

## 核心摘录

1. **公众号章节：** 训练范式（[多模空间第二篇盘点](../blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md)）
2. **机构：** 华盛顿大学（美）；亚马逊 FAR（美）
3. **文内评测：** OG-Bench、LIBERO（IsaacLab）；WidowX 250、Franka Panda 实机
4. **导读要点：** BC 动作分布过窄限制 RL 探索；TMRL 用扩散步调制预训练拓宽分布。

## 对 wiki 的映射

- [paper-tmrl-diffusion-timestep-pretraining](../../wiki/entities/paper-tmrl-diffusion-timestep-pretraining.md)
- [第二篇技术地图](../../wiki/overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)

## 一手全文核对

- **固定原文：** <https://arxiv.org/pdf/2605.12236v2>
- **核对范围：** §IV–VII、图 4/6、算法 1–2、附录理论及真机训练细节。
- **通读：** 已完成

预训练对条件输入加已知强度的噪声，冻结条件平滑的基础策略，微调时高层共同选 z 和条件平滑幅度 σ。理论以条件分布距离为平滑对象，区别每帧给执行动作加白噪声。

工程边界：先核对基策略预训练时学习了噪声条件；只有推理端临时加噪不是复刻此方法。检查相邻上下文的动作覆盖及无噪声时的辨别能力。

[对应节点](../../wiki/entities/paper-tmrl-diffusion-timestep-pretraining.md)。
