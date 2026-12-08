# Live Imitation: Robot Learning in Minutes｜作者原文

- **作者：** Aneesh Muppidi、Lars Ankile、John Hua Yao、Ajay Sridhar、Ji Woong Kim、Chelsea Finn
- **机构：** Stanford University
- **类型：** paper（作者项目页公开预印本）
- **链接：** <https://aneeshers.github.io/live-imitation/assets/live_imitation.pdf>
- **项目：** <https://aneeshers.github.io/live-imitation/>
- **代码：** <https://github.com/Aneeshers/live-imitation>
- **核对日期：** 2026-12-08
- **核对范围：** 32 页作者 PDF，第 1–6 节、算法 1/2 与附录 A–F；对照作者项目页和公开源码。未确认有独立 arXiv 编号。
- **通读：** 已完成
- **Wiki：** [Live Imitation](../../wiki/entities/paper-live-imitation.md)

## 实验口径

作者在九项真机双臂任务上报告最佳适用变体：七项从机器人通电起 17–40 分钟达到 88%–100%，另外两项在一小时内达到 63%–69%。表 4 对照中的成功率每个检查点按 16 次独立评估回合计；剪纸 20 分钟、倒酒 22 分钟均报告 100%，不等于不需要操作者教导或可跨任务迁移。附录 F 的穿针试验单次分叉显示，冻结后给 critic 更多更新预算，按分钟更快；按 critic 更新数对齐，两残差配置曲线相近。
