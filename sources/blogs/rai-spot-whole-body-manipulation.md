# Whole-Body Manipulation Outside the Lab

- **类型：** 官方技术博客
- **机构：** 机器人与人工智能研究所（RAI Institute）
- **发布日期：** 2026-10-27
- **入库日期：** 2026-10-29
- **通读：** 已完成
- **核对范围：** 已通读 RAI Institute 官方技术博客 `whole-body-manipulation-outside-the-lab/` 全文（Spot 五目深度相机机载感知、Crossfade RL 蒸馏及 15 kg 轮胎室外全身操作验证）。
- **原文：** <https://rai-inst.com/resources/blog/whole-body-manipulation-outside-the-lab/>
- **主要贡献者：** Leonor Fermoselle、Maks Sorokin 等
- **开放情况：** 截至入库日，文章未提供本系统训练、部署代码或权重链接；不据此推断其他项目的开放状态。
- **知识节点：** [Spot 机载感知全身操作](../../wiki/entities/rai-spot-perceptive-manipulation.md)

## 内容摘要

此前系统用外部动捕定位轮胎、桌面工作站运行控制，并由脚本切换技能。新系统用 Spot 的五个机载深度相机和机载 Mac Mini 完成感知、技能选择与控制；目标位置由视觉里程计在全局参考系中跟踪。

低层 RL 运动策略维持行走和平衡，技能策略以 50 Hz 输出 3 个基座速度调整量与 7 个机械臂关节目标调整量。各技能在仿真中训练，轮胎质量、摩擦和尺寸随机化。Crossfade RL 在强化学习持续进行时，通过蒸馏逐步用间歇可见位姿、深度图编码器替换精确状态编码器。门控网络负责技能切换。

官方在四种实验室外场地展示同一 15 kg 轮胎的扶起、滚动和拖拽；推倒后可切换回扶起。文章未给出这些场景的成功率。视觉策略可能把人物或其他深度图中的团块误认作轮胎；系统尚未针对避障训练，测试限于单轮胎和平地。货车拉出与托盘堆叠尚未接入门控网络。
