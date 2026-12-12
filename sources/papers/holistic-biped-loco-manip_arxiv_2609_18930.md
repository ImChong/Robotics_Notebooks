# 双足整体 loco-manip（arXiv:2609.18930）

- **通读：** 已完成
- **核对范围：** [arXiv 2609.18930v1](https://arxiv.org/html/2609.18930v1) §I–V，表 I–III 和图 2–5及参考文献；HTML 快照 SHA-256 `81762a42ef29358024b024f735e662c682ed2a045420d3d23da4019e3ddaaa2b`。仅静态核对；未运行仿真、训练或真机。
- **原文口径：** 对象是 TRON 1 双足底座加 ARX L5 手臂的单臂移动操作平台，而非双足双臂人形。Jetson 上的 FAST-LIO2 是定位输入；VR、扩散策略与脚本是同一接口的不同高层命令源，不是三种独立全身控制器或三组真机成功率。


> 来源归档（paper）

- **标题：** Learning Holistic Whole-Body Loco-Manipulation with a Bipedal Mobile Manipulator
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.18930>
- **PDF：** <https://arxiv.org/pdf/2609.18930>
- **入库日期：** 2026-09-20
- **一句话说明：** 统一 WBC 仅输入 6-DoF 末端目标；reward gating 平衡跟踪/移动/平衡；Transformer+GRU+dynamics aux；真机可接 VR/Diffusion/scripted 末端命令。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-20）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-09-14_18.md)
2. **机制：** Single RL whole-body policy from EE target only; reward gating; history encoder with dynamics prediction.

**对 wiki 的映射**

- [paper-holistic-biped-loco-manip](../../wiki/entities/paper-holistic-biped-loco-manip.md)
