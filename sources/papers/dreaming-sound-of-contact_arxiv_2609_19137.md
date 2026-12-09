# Dreaming the Sound of Contact（arXiv:2609.19137）

> 来源归档（paper）

- **标题：** Dreaming the Sound of Contact: Leveraging Video and Audio Generation for Zero-Shot Force-Aware Manipulation and Data Generation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.19137v2>
- **PDF：** <https://arxiv.org/pdf/2609.19137v2>
- **项目页：** https://dreamingcontactsound.github.io/
- **核对范围：** 全文 §I–V、图 1–6、表 I–III、式 (1)–(14) 与附录的通用/逐任务生成提示。
- **通读：** 已完成
- **入库日期：** 2026-09-20
- **一句话说明：** Seedance 2.0 联合生成视频与音频；视频得运动轨迹，音频响度构造期望力曲线，1 kHz 阻抗+力调节闭环执行；四类任务 40 次试验力感知 90% vs 运动学 20%。

## 开源状态

- 公开论文及演示入口；未核实本文完整可运行实现或数据下载。

## 核心摘录

1. **策展来源：** [具身智能小站 11 篇盘点](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)
2. **机制：** MolmoPoint+SAM2+TAPIP3D 从视频得 EE 路径；SAM-Audio 分离接触声并映射响度→力曲线；Franka 力调节闭环。

## 原文核对要点

- §IV-A、表 I：在 Franka Panda 上，四种任务各用 10 个不同生成视频提取的轨迹；相同轨迹分别做有力调节和无力调节对照。有力调节白板擦拭 10/10、胡萝卜削皮 9/10、巧克力盒堆放 9/10、按灯开关 8/10；运动学对照为 0/10、5/10、3/10、0/10。触发 20 N 保护停机计失败。
- §IV-B、表 II：同一轨迹改用 15 N 常值与上限 15 N 的音频形变力曲线，擦拭为 2/10 对 10/10；10 N 常值仍有 8/10，不能把收益归因于精确跟踪某条唯一正确的力曲线。
- §IV-C：合成锤击对中 18/20 次保留提示中的相对力度排序，检验的是生成音频排序，不是音频测力标定。
- §IV-D、表 III：每任务保留 50 条成功真机 rollout 训练任务专用 Diffusion Policy；加入接触力观测后测试从 29/40 增至 34/40。两路模型都只输出末端位姿，不能与前述零样本力调节执行混为一谈。

**对 wiki 的映射**

- [paper-dreaming-sound-of-contact](../../wiki/entities/paper-dreaming-sound-of-contact.md)
