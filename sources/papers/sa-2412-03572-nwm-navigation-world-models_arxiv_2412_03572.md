# NWM

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2412.03572v2>
- **PDF：** <https://arxiv.org/pdf/2412.03572v2>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2412.03572v2 正文第 1–6 节、图 1–15、表 1–9 与补充材料第 7–8 节

## 原文核对

- RECON 的两秒轨迹评测中，独立规划 ATE/RPE 为 1.13/0.35，重排 32 条 NoMaD 候选为 1.78/0.48。加入 Ego4D 后 Go Stanford 的四秒预测 LPIPS 从 0.658 降到 0.652，同期 RECON 从 0.295 升到 0.368。表 8 的 4-bit 加速属于估算。
- NWM 的 CDiT 以历史帧、相对位移和动作作为生成条件，规划时用候选生成结果与视觉目标对照。长 rollout 可逐渐回落到训练分布，动态行人也较难。
- 对应条目：[NWM](../../wiki/entities/paper-sa-2412-03572-nwm-navigation-world-models.md)
- 官方项目页核查：[sa-2412-03572-nwm-navigation-world-models-project](../sites/sa-2412-03572-nwm-navigation-world-models-project.md)。
- 源码运行入口：[facebookresearch-nwm](../repos/facebookresearch-nwm.md)。
