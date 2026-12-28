# SliderEdit++：Improved Slider Trajectories in Instruction-Based Image Editing

- **论文：** [arXiv:2610.14253v2](https://arxiv.org/abs/2610.14253v2) · [PDF](https://arxiv.org/pdf/2610.14253v2)。
- **机构：** Adobe Research、University of Maryland。
- **核对范围：** v2 共 20 页，§1–6、表 1–4、Algorithm 1、附录 A–E、图 1–17 的图注/定量与文本说明；官方项目页与固定仓库根文件。未声称复现生成模型。
- **通读：** 已完成
- **项目：** [作者项目页](https://armanzarei.github.io/SliderEditPlusPlus/)。
- **代码：** [固定提交 7e19ee9](https://github.com/ArmanZarei/SliderEditPlusPlus/tree/7e19ee921c3523f6e0779c63fb8e8f2c8ae48e39)，仓库仅 README Coming soon；项目页代码与 benchmark Coming Soon，无已确认可下载的模型权重、数据、许可证及执行脚本。未独立确认 ICLR 2027 接收。

## 核读结论

- 285 个样本（57×5）；7 类编辑轴，对每个滑块渲染 8 个位置。
- 训练骨干 FLUX-Klein-4B，rank32，8×H100、1000 updates。速度/语义中点、谱范数与多滑块绝对余弦损失分别处理不同失效。
- 表 1：0.8116 对 0.6847，相对 +18.5337%；同骨干表 2 为 0.7209 → 0.8116，不能把不同骨干和步数的优势全归因于正则。
- 表 3 多滑块、表 4 少步消融和人评均属作者报告；表 4 默认 8 步评分与表 1 不同，原文未给出相同口径进一步核定。
- 附录 C 的 VLM 与视觉 embedding 是代理指标，未给出物理连贯性或机器人策略验证；没有独立执行代码，算术复核仅验证相对增益与任务规模。

[独立节点](../../wiki/entities/paper-slideredit-plusplus.md)
