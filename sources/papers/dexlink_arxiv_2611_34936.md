# DexLink: Synthesizing Dexterous Behaviors from Chained Hand-object Poses

- **作者：** Meenal Parakh、Deep Patel、Beining Han、Jia Deng
- **机构：** 普林斯顿大学（Princeton University）、NEC 美国研究院（NEC Laboratories America）
- **版本：** arXiv:2611.34936v1，2026-11-25
- **原文：** [摘要](https://arxiv.org/abs/2611.34936) · [HTML](https://arxiv.org/html/2611.34936v1) · [PDF](https://arxiv.org/pdf/2611.34936v1)
- **项目：** [演示归档](../sites/dexlink-project.md) · [源码与资源](../repos/dexlink.md)
- **核对范围：** v1 正文 §1–5、局限及附录 A–D；核查图 7–10 和表 1–2、16 的条件。未运行 GPU 学习或真机实验。
- **通读：** 已完成

- §3 以带时间的物体状态路点和只在指定路点定义的静态手—物模板表达意图。模板由源物网格、源物坐标系内的人手关键点、源到目标的旋转组成。重定向用手形和近表面关系联合优化，再在物体局部系插值为参考。
- §3.3：Genesis 中以参考为中心加有界腕/指动作残差，结合任务成功、物体及机器人参考、手物互动与平滑奖励；训练沿碰撞修正参考采样重置点。
- §4.1：提举有 13/20 个尺寸条件达到完全成功，极端尺度会失效。动态香蕉交接比翻开笔记本更依赖密集锚点。密集参考另用最多 250k 步与去模板奖励版本，最佳种子不等同于三种子均值。
- 图 9、附录 D.4：Franka + XHand + RealSense，抓提后离地保持约 1 分钟为成功；各 10 次，已见马克杯 7/10、芥末瓶 9/10，未见杯 6/10、未见积木 8/10。其余多步、双手和动态任务的主要证据在仿真。
- 图 10：共享策略在 30 个训练变体平均 69.9%，放置子组 0%；两个新杯尺度零样本 50%，继续训练所需步数约为从头训练的四分之一。

- **对应知识页：** [DexLink](../../wiki/entities/paper-dexlink-chained-hand-object-poses.md)
