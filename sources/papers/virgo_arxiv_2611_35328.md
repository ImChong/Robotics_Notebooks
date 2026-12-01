# VIRGO: A Visuomotor Generalist for Whole-Body Humanoid Interaction

- **类型：** paper
- **作者：** Jinxian Zhou、Lin Wu、Xiangyu Huang、Yifan Sun、Siyuan Li、Peiqi Yu、Ziyu Xu、Changliu Liu
- **机构：** 卡内基梅隆大学、格拉斯哥大学
- **版本：** arXiv:2611.35328v1，2026-11-25（arXiv 提交日期）
- **链接：** [摘要](https://arxiv.org/abs/2611.35328v1) · [HTML](https://arxiv.org/html/2611.35328v1) · [PDF](https://arxiv.org/pdf/2611.35328v1)
- **项目页：** https://virgo-humanoid.github.io/
- **核对范围：** v1 PDF 全文 19 页，正文 §1–6、表 1–2 及补充材料 A–F（教师训练、蒸馏、重定向、机载感知与部署、真机例子、直接通用强化学习对照）；交叉核对官方项目页。未自行复现实验。
- **通读：** 已完成
- **开放状态：** 截至 2026-12-01，官方项目页可查看论文、方法图和演示，未列 VIRGO 的可运行训练或部署代码、模型权重及专用训练集下载入口。正文引用的上游方法不等同于 VIRGO 的实现。

## 原文定位

- §3、附录 A–C：交互保留的参考生成和分组特权教师；学生在混合 BC 与在线 DAgger 采集中接收教师动作标签。
- §4、附录 D–E：单一冻结策略在 G1 上跟踪人类动捕和视频衍生的参考；真机成功和仿真 Progress 定义不同。
- §5、附录 F：未见参考采用同一任务族内隔离轨迹；姿态误差只在失败前计算，不能用较低误差替代完整执行指标。附录直接通用 RL 对照另按整条动作成功判定，不与主表 Progress 混用。

见[项目页归档](../sites/virgo-humanoid.md)和[独立详情节点](../../wiki/entities/paper-virgo-2611-35328.md)。
