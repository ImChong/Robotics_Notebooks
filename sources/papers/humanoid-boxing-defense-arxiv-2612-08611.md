# Vision-Based Punch Evasion and Rapid Stance Recovery for Humanoid Boxing Defense

- **类型：** arXiv 预印本
- **作者：** Kai S. Yun、Andrea Goertzen、Zeyang Li、Sunbochen Tang、Navid Azizan
- **机构：** 麻省理工学院（MIT）
- **版本：** 2612.08611v1，2026-12-05
- **原文：** [摘要](https://arxiv.org/abs/2612.08611v1) · [PDF](https://arxiv.org/pdf/2612.08611v1) · [HTML](https://arxiv.org/html/2612.08611v1)
- **项目页：** [Azizan Lab](https://azizanlab.github.io/humanoid-boxing-defense/)
- **核对范围：** v1 正文 §I–VI、式 (1)–(8)、图 1–2、表 I–II、表下注和参考资料；单独核验项目页的演示与代码状态。
- **通读：** 已完成

## 原文核对

- **机制（§II–III）：** Reach-avoid 把不触发失败和尽早恢复合并为同一目标。机载深度与本体感知提供给 actor；critic 在仿真训练中可以使用真值。冻结的站立策略提供名义关节目标，残差网络调节；不需要给机器人指定一条防御参考动作，但仿真训练环境仍用到动作数据。
- **评测（§IV–V）：** 训练匹配仿真 96.75%，真机时间分布匹配仿真 78.85%，每行均为 2,000 回合；G1 真机 19/25（76%），另外 4 次未保持所需间隙、2 次跌倒。
- **计时（§V，图 1，表 II）：** 0.37 s 是试验视频估算的最短预计接触时间，不是控制响应延迟。真机成功回合撤回后的站姿恢复中位数为 0.47 s。仿真以首次满足恢复条件为准，真机以视频中近直立姿态维持 0.5 s 为判据，不能直接比较延迟。
- **复现边界：** 官方项目页有图表和演示，代码按钮标注待发布；未核实可下载的训练或部署实现、策略权重。

## 对 wiki 的映射

- [人形机器人视觉闪避与快速姿态恢复](../../wiki/entities/paper-humanoid-boxing-defense.md)
