# N₀-VTLA: Scaling Vision-Tactile-Language-Action Model with Latent Tactile Tokens｜论文原文核对

- **类型：** paper
- **arXiv 版本：** [2607.23782v1](https://arxiv.org/abs/2607.23782v1)
- **原文 PDF：** https://arxiv.org/pdf/2607.23782v1
- **通读：** 已完成
- **核对范围：** 正文 §1–8 与附录 A–F（数据卡、计算、数据校验、部署、评测、ALTER）。
- **核对日期：** 2026-12-08。

## 评测与适用边界

九项 NeoReal 任务平均成功率 47.2% 对 π₀.₅ 的 29.4%，独立进度指标为 56.8 对 42.3。20 项仿真均值 63.8% 对 44.0%。同用 ALTER 的真机毛巾、装袋、折纸箱分别 95/80/75% 对 90/75/60%；离线语料包括人类示范、自主和人类干预轨迹，不是无人工采集。

**实现复核：** [固定源码](https://github.com/neoteai/N0-VTLA/tree/5146e06499099fb14fcc44afdf037b6eeeeaeb89)及作者 [基础权重](https://huggingface.co/NeoteAI/n0-vtla-base)。仓库原始材料许可为 CC BY-SA 4.0；权重适用 Gemma 条款。WebSocket 推理入口、触觉预测与动作积分实现可静态检查。

本次仅核对一手论文或公开项目材料，未下载模型、执行仿真、训练或上机。

对应[知识页](../../wiki/entities/paper-n0-vtla.md)。
