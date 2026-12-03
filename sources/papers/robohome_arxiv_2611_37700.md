# RoboHome 原文核对 / Whole-Home Simulation Scene and Data Generation

- **原文：** [arXiv:2611.37700v1](https://arxiv.org/abs/2611.37700v1) · [PDF](https://arxiv.org/pdf/2611.37700v1) · [项目页](https://roboparty.github.io/RoboHome/)。
- **作者与时间：** Haifeng Zhang、Yuchen Wang、Yuchen Bian 等，Qiaozhi Wang 通讯；2026-11-27 提交。
- **核对范围：** 34 页 v1 正文与附录 A–G；图 2 的双链路、表 3/5/6 的评测与消融，以及附录 B/C 的动作合同与规模口径。
- **通读：** 已完成
- **复现入口：** [固定源码核对](../repos/roboparty-robohome.md)。项目页明示视频加速展示，不是实测真机速度。

## 核对摘记

- 房屋来自 RPLAN 户型；在保持建筑尺度和家具原始尺寸的前提下先预排语义包络，再联合搜索资产和姿态，并核对门、支撑、通行和操作区。120K+ 是资产来源口径，附录表 S3 的运行合格模型为 19,795。
- 轨迹先用生成视频给出动作形态，代码专家再用仿真真值定位终点、修正跟踪误差并回滚重试；确定性重放后的通过轨迹才保存。
- 主实验 20 户型 × 3 种子；RoboHome 保存 55/60。主实验质量仅对成功生成的场景计算，0.2% 是碰撞物体率，不是碰撞场景率。
- 60K+ 轨迹约 750 小时，覆盖 G1、RP1、Luna；定量轨迹和策略验证仅为 G1 仿真，不外推真机或跨本体性能。
