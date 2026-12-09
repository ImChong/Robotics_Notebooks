# OpenDexGrasp（arXiv:2609.18117）

> 来源归档（paper）

- **标题：** OpenDexGrasp: Open-vocabulary Task-Oriented Dexterous Grasping
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.18117v4>
- **PDF：** <https://arxiv.org/pdf/2609.18117v4>
- **项目页：** https://opendexgrasp.github.io/
- **核对范围：** 全文 §1–8、图 1–5、表 1–4，附录 A–D（实现参数、OpenDexVerse 构建、评测口径与真机协议、直接抓取生成消融）。
- **通读：** 已完成
- **入库日期：** 2026-09-20
- **一句话说明：** 自然语言功能意图 + 多视角 RGB + 点云几何 → 高 DoF 任务导向抓取；C2A 数据：1.24M 自动合成 + 27.42k 遥操作对齐；真机平均成功率 72.0%。

## 开源状态

- [官方仓库](https://github.com/opendexgrasp/OpenDexGrasp) 根目录只见 README，标注待发布，未确认可运行实现、权重或数据下载。

## 核心摘录

1. **策展来源：** [具身智能小站 11 篇盘点](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)
2. **机制：** VLM 语义 token + 点云几何 → flow-matching action expert 直接生成功能抓取；affordance 作辅助监督非级联瓶颈。

## 原文核对要点

- §4、表 1：OpenDex-Scale 的 124 万为自动合成总数，约 55.72 万被标为功能性抓取；OpenDex-Align 的 2.742 万包括遥操作与同类实例迁移，不是 2.742 万条独立人工示范。
- §6.2、表 2：功能抓取仿真成功率为已见 68.07%、未见 62.96%；CLIP 增强且使用同一数据训练的 DexGraspNet 2.0⋆ 为 50.88%、43.22%。§6.3 各划分加权成功率 71.65%，移除功能部位监督后为 67.49%。
- §6.4、附录 C.4：Franka Panda 上装 Sharpa Wave Hand，D435 估计物体位姿；五个已见、五个未见物体各执行 10 个**人工事先排除桌面碰撞或遮挡后的**候选，抓取后另沿闭合方向加 0.05 rad；报告成功率 72/100 vs 对照 59/100。成功定义为抓起目标，不是完整完成对应工具任务。

**对 wiki 的映射**

- [paper-opendexgrasp](../../wiki/entities/paper-opendexgrasp.md)
