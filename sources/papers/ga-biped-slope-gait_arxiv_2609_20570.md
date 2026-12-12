# GA 坡面双足（arXiv:2609.20570）

- **核对范围：** [arXiv 2609.20570v1 PDF](https://arxiv.org/pdf/2609.20570v1)，共 4 页；核对§I–VIII、表 I、图 1–5 和参考文献。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** Walking on the Slope: Stable Bipedal Gaits with Genetic-Algorithm-Optimized Trajectories
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.20570>
- **PDF：** <https://arxiv.org/pdf/2609.20570>
- **入库日期：** 2026-09-20
- **一句话说明：** 8-DoF 运动学 + Newton–Euler 动力学；GA 优化三项轨迹参数 + ZMP 惩罚；最快 0.5 s 步周期、最高 22.5° 坡面仿真稳定。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-20）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-14_18.md)
2. **机制：** GA trajectory optimization with ZMP feasibility penalty on 8-DoF biped model.

**对 wiki 的映射**

- [paper-ga-biped-slope-gait](../../wiki/entities/paper-ga-biped-slope-gait.md)

## 复核补记 · 2026-12-12

- §VII–VIII 的 22.5° 是重优化后名义脚尺寸的仿真结果；30° 要增大脚长才使 ZMP 轨迹重新落入多边形，且依然有打滑限制。
- 把 ZMP 多边形余量和坡面摩擦可行性分别验收；平地 0.5 秒是该模型的临界附近，不是实机节拍。短节拍下 LIPM 与八自由度完整模型的预测会分歧。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-ga-biped-slope-gait.md)。
