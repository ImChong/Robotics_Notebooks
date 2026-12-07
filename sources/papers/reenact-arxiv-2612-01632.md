# Re-enact, Don't Reconstruct: Compiling Human Videos into Physically Grounded Humanoid Data

- **原文：** [arXiv:2612.01632v2](https://arxiv.org/abs/2612.01632v2) · [HTML](https://arxiv.org/html/2612.01632v2) · [PDF](https://arxiv.org/pdf/2612.01632v2)。
- **作者：** Zhuo Chen、Yuyu Yang、Heyang Zhang、Chengkun Li、Chenglei Li、Zhongxing Ren、Haoyu Lei、Ling Ding、Yi Gu、Peng Su、Jin Pan。前三位共同贡献，Jin Pan 为通讯作者。
- **机构：** 引望（Yinwang Intelligent Technology）、香港中文大学（The Chinese University of Hong Kong）。
- **版本：** 2026-12-01 初稿，2026-12-03 修订 v2。
- **通读：** 已完成
- **核对范围：** v2 21 页，正文第 1–5 节、表 2–5、图 6–7、附录 A–D（含训练接受条件、语义复核成本及校验器定义）；检查论文引用、arXiv 与公开项目入口。
- **公开状态：** 可查论文和补充材料；未核实作者发布的 ReEnact 端到端编译器、重演数据或训练权重。论文所用 Unitree 模型、仿真器与 SIMPLE 是上游组件，不是此实现。
- **对应节点：** [ReEnact](../../wiki/entities/paper-reenact.md)。

## 要点与核验边界

1. §3 与附录 D：用单路 RGB 读动作事件，生成场景及技能段的 TOML 规范；目标是机器人可行的近似场景，不是稠密还原原人的动作。低成本检查先行，动力学失败的轨迹先局部重规划，再把结构化诊断交给智能体修规范。
2. §4.2 与附录 C：ACE 头戴/室内视频分别处理。物理可行、语义复现和标签一致是三种不同指标。深度引导的外观迁移后仍会过滤，保留片段的误差不是全量结果。
3. §4.5 表 4、5：17 任务同配方对照，原示范 424/680、编辑回放 396/680、重演 453/680。16 任务 L0–L2 的 68.8% 对 59.6% 使用的是 30k 公开检查点，不能和 17 任务的同配方对照混为一组。
4. 表 S3–S4：五类模拟搬箱任务共 500 段生成轨迹，每类 90 训练/10 验证；在 200 个未见偏移回合上，头戴单视角 47/200、双视角 110/200。均为仿真，不是零样本真机成功率。
