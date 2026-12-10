# EchoNav: Evidential BEV Completion from Historical Observations for Visual Navigation

- **类型：** arXiv 预印本
- **作者：** Diwen Liu、Yiyang Shao、Borui Wang、Chi Zhang、Jizhuo Chen、Jiaming Wang、Benyun Zhao、Zhongyu Li、Yunhui Liu
- **机构：** 香港中文大学、香港大学、新加坡国立大学
- **原文链接：** [arXiv v3](https://arxiv.org/abs/2610.27616v3) · [PDF v3](https://arxiv.org/pdf/2610.27616v3) · [HTML v3](https://arxiv.org/html/2610.27616v3)
- **历史版本：** [v1，2026-10-20](https://arxiv.org/abs/2610.27616v1) · [v2，2026-11-03](https://arxiv.org/abs/2610.27616v2) · v3，2026-11-04
- **核对范围：** v3 全 9 页，包括 §I–V、公式 (1)–(11)、图 1–6、表 I–II 和参考文献；v1 仅对照摘要中旧版数字。
- **通读：** 已完成

## 原文要点

1. §III-A/B：以最新机器人坐标系下的地图为锚，冻结 VGGT-Omega 对 RGB 窗口联合编码。共享历史解码器产生逐格残差，每个栅格在历史残差与零残差之间做选择，无循环地图状态或显式几何重投影。映射到 [EchoNav 核心原理](../../wiki/entities/paper-echonav.md#核心原理)。
2. §III-C–E：区分历史中观测到的自由格、支持区域与其余区域内的占用证据；从 Beta 混合方差、支持度和占用判别强度构造置信度。规划使用另一个不含判别强度因子的可靠性项。映射到 [EchoNav 工程实践](../../wiki/entities/paper-echonav.md#工程实践)。
3. §IV：在训练场景之外核查占用、选择性融合和导航。仿真顺序双目标 86.3%（v1 摘要为 89.6%）；物理试验的 73.3% 指 20 场景共 60 次麦克纳姆轮底盘试验，不是人形或四足结果。映射到 [EchoNav 评测](../../wiki/entities/paper-echonav.md#评测)。

## 公开状态

截至 2026-12-10，v3 未列出项目主页、EchoNav 实现、检查点或派生训练集的可下载入口，以论文标题、arXiv ID、作者及项目名交叉检索未核实独立官方发布。上游 VGGT-Omega 和源仿真场景并非 EchoNav 实现或配套数据的替代品。
