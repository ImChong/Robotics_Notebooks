# 运动学-触觉对齐灵巧重定向（arXiv:2610.39582）

- **通读：** 已完成
- **核对范围：** [arXiv 2610.39582v1](https://arxiv.org/html/2610.39582v1) §I–V，表 I–II，图 3及参考文献；HTML 快照 SHA-256 `cbaf31883866e3cbdb340e205b03081d846bb7b1195ea1f5cb376dc2cd8b31d5`。仅静态核对；未运行仿真、训练或真机。
- **原文口径：** 三种纸杯有效载荷各 20 次，96.7% 对应 58/60；硬件回放为示范速度的 0.2 倍。120 Hz 是新目标的更新速率，UR7e 与 Sharpa Wave 执行控制为 100 Hz，手指触觉采样为 30 Hz；三者不同，亦非闭环周期。


> 来源归档（paper）

- **标题：** Kinematic-Tactile Aligned Dexterous Retargeting with Contact Wrench Space Alignment
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.39582>
- **PDF：** <https://arxiv.org/pdf/2610.39582>
- **作者：** He, Xinyuan, Xu, Ziheng, Chen, Yueyuan, Ye, Yufan, Tan, Yuanshuo, Pan, Huiming, Meng, Jianjun, Jiang, Shuo et al.
- **arXiv 评论栏：** （无）

- **入库日期：** 2026-11-02
- **一句话说明：** 通过接触力旋量空间对齐实现运动学与触觉联合灵巧重定向。

## 开源状态

- arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.26-10.30前沿论文动态】Manipulation 57篇](../blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md)
2. **周报所述问题：** 传统人手到机器人灵巧手的重定向主要匹配关节姿态，无法保留人类操作中的接触力信息。
3. **周报所述创新点：** 提出三阶段运动学—触觉联合重定向框架。先对齐手部运动和接触几何，再构建人手接触力旋量支持空间，最后优化机器人指尖接触力并转换为关节位置修正。真实机器人倾倒实验中的轨迹重放成功率达到 **96.7%**。
4. **arXiv 摘要（英文节选）：** Human demonstrations provide a natural and scalable source of data for learning dexterous manipulation policies. However, existing retargeting methods primarily transfer human kinematics, while the tactile information underlying physical interaction is rarely preserved across embodiments. To address this limitation, we present a hierarchical three-stage framework for kinematic-tactile aligned dexterous retargeting.

**对 wiki 的映射**

- [paper-kinematic-tactile-aligned-dexterous-retargeting](../../wiki/entities/paper-kinematic-tactile-aligned-dexterous-retargeting.md)
