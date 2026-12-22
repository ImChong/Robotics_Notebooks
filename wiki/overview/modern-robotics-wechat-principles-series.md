---
type: overview
tags: [modern-robotics, kinematics, motion-planning, twist, goodman-wechat, fundamentals]
status: complete
updated: 2026-12-22
related:
  - ../concepts/configuration-space.md
  - ../formalizations/spatial-twist-wrench-poe.md
  - ../formalizations/homogeneous-coordinates-transform.md
  - ../formalizations/lie-group-rigid-body-motions.md
  - ../formalizations/forward-kinematics.md
  - ../formalizations/se3-representation.md
  - ../entities/modern-robotics-book.md
  - ../overview/shenlan-embodied-ai-fundamentals-series.md
original:
  - ../../sources/papers/modern_robotics_textbook.md
sources:
  - ../../sources/papers/modern_robotics_textbook.md
  - ../../sources/raw/wechat_modern_robotics_album_4521219024549937157.json
  - ../../sources/raw/wechat_modern_robotics_album_4521219024549937157.md
  - ../../sources/blogs/wechat_goodman_cspace_robot_motion_planning.md
  - ../../sources/blogs/wechat_goodman_modern_robotics_ch3_planar_rigid_motion.md
  - ../../sources/blogs/wechat_goodman_modern_robotics_ch3_rotation_angular_velocity.md
  - ../../sources/blogs/wechat_goodman_homogeneous_transform_why.md
  - ../../sources/blogs/wechat_goodman_spatial_twist_why.md
  - ../../sources/blogs/wechat_goodman_twist_velocity_field_6d.md
  - ../../sources/blogs/wechat_goodman_screw_axis_not_joint_axis.md
  - ../../sources/blogs/wechat_goodman_exponential_coordinates_twist.md
  - ../../sources/blogs/wechat_goodman_spatial_wrench_why.md
  - ../../sources/blogs/wechat_goodman_forward_kinematics_poe.md
summary: "沿《Modern Robotics》第 2–4 章把专辑的十个主题串成从位形空间、刚体运动、旋量到指数积正运动学的阅读路线。"
---

# 《Modern Robotics 原理精读》微信专辑地图

> **本页定位**：为公众号 [**Modern Robotics 原理精读**](https://mp.weixin.qq.com/mp/appmsgalbum?__biz=Mzg2ODgxOTA1Mw==&action=getalbum&album_id=4521219024549937157) **已入库 10/10 篇** 提供阅读顺序与 wiki 挂接；不复述全书，只保留 **专栏顺序、子节点分工、与教材/深蓝专栏关系**。清单见 [`sources/raw/wechat_modern_robotics_album_4521219024549937157.json`](../../sources/raw/wechat_modern_robotics_album_4521219024549937157.json)。

## 一句话定义

这十个主题从关节变量描述的位形出发，用齐次矩阵表示位姿，用旋量表示运动，再把各关节运动的指数映射按顺序相乘，得到末端位姿。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| C-space | Configuration Space | 位形空间；规划的主战场 |
| SE(3) | Special Euclidean Group in 3D | 三维刚体位姿群 |
| PoE | Product of Exponentials | 指数积正运动学 |
| FK | Forward Kinematics | 关节角 → 末端位姿 |
| MR | Modern Robotics | Lynch & Park 教材简称 |

## 为什么重要

同一个末端运动可以用基座坐标系或末端坐标系描述。参考系决定旋量的分量，也决定初始位姿矩阵在乘积中的位置。阅读时把前一节的符号带进下一节，能更早发现变换顺序错误。

## 流程总览

```mermaid
flowchart TB
  A["01 C-space 与 dof"]
  B["02–03 平面 SE(2) / SO(3) 旋转"]
  C["04 齐次变换 SE(3)"]
  D["05–08 Twist · Screw · exp/log"]
  E["09 Wrench"]
  F["10 PoE 正运动学"]
  A --> B --> C --> D --> E --> F
  F --> G["IK · 雅可比 · WBC"]
```

## 专辑目录与 wiki 挂接

| # | 标题 | blog 归档 | 主 wiki 节点 |
|---|------|-----------|--------------|
| 1 | 从真实空间到 C-space | [wechat_goodman_cspace_robot_motion_planning.md](../../sources/blogs/wechat_goodman_cspace_robot_motion_planning.md) | [configuration-space.md](../concepts/configuration-space.md) |
| 2 | MR 第 3 章（1）平面刚体运动 | [wechat_goodman_modern_robotics_ch3_planar_rigid_motion.md](../../sources/blogs/wechat_goodman_modern_robotics_ch3_planar_rigid_motion.md) | [lie-group-rigid-body-motions.md](../formalizations/lie-group-rigid-body-motions.md) |
| 3 | MR 第 3 章（2）旋转与角速度 | [wechat_goodman_modern_robotics_ch3_rotation_angular_velocity.md](../../sources/blogs/wechat_goodman_modern_robotics_ch3_rotation_angular_velocity.md) | [se3-representation.md](../formalizations/se3-representation.md) |
| 4 | 为什么用齐次变换矩阵 | [wechat_goodman_homogeneous_transform_why.md](../../sources/blogs/wechat_goodman_homogeneous_transform_why.md) | [homogeneous-coordinates-transform.md](../formalizations/homogeneous-coordinates-transform.md) |
| 5 | 为什么用运动旋量 | [wechat_goodman_spatial_twist_why.md](../../sources/blogs/wechat_goodman_spatial_twist_why.md) | [spatial-twist-wrench-poe.md](../formalizations/spatial-twist-wrench-poe.md) |
| 6 | Twist 与 6 维速度场 | [wechat_goodman_twist_velocity_field_6d.md](../../sources/blogs/wechat_goodman_twist_velocity_field_6d.md) | 同上 |
| 7 | 螺旋轴 ≠ 关节轴 | [wechat_goodman_screw_axis_not_joint_axis.md](../../sources/blogs/wechat_goodman_screw_axis_not_joint_axis.md) | 同上 |
| 8 | 指数坐标 exp/log | [wechat_goodman_exponential_coordinates_twist.md](../../sources/blogs/wechat_goodman_exponential_coordinates_twist.md) | 同上 |
| 9 | 为什么用力旋量 | [wechat_goodman_spatial_wrench_why.md](../../sources/blogs/wechat_goodman_spatial_wrench_why.md) | 同上 · [contact-wrench-cone.md](../formalizations/contact-wrench-cone.md) |
| 10 | 正运动学算什么 | [wechat_goodman_forward_kinematics_poe.md](../../sources/blogs/wechat_goodman_forward_kinematics_poe.md) | [forward-kinematics.md](../formalizations/forward-kinematics.md) |

## 与姊妹专栏的关系

| 资源 | 分工 |
|------|------|
| [深蓝《具身智能基础》](shenlan-embodied-ai-fundamentals-series.md) | 具身 L0 工程直觉 + RL/运控接口；齐次/李群/ FK–IK–雅可比 |
| **本专辑** | *Modern Robotics* 原书顺序的 twist/PoE/C-space 精读 |
| [Modern Robotics 实体](../entities/modern-robotics-book.md) | 教材 PDF、视频与官方代码入口 |

## 工程实践

- **第 1 篇对应第 2 章摘要。** 先写关节变量和独立约束。平面二连杆的两个转角是位形变量，末端平面位置由两角共同决定。
- **第 2–9 篇对应 §3.2–3.5。** 给变换写上坐标系下标，用 $T_{ab}T_{bc}=T_{ac}$ 检查相邻参考系。把速度旋量和力旋量表示在同一系下，检查两者内积给出的功率在换系前后是否一致。
- **第 10 篇对应 §4.1。** 用空间螺旋轴写二关节的指数积 $T(\theta)=e^{[S_1]\theta_1}e^{[S_2]\theta_2}M$。零位应得到 $M$，再单独转动每个关节，检查轴向与转角符号。

## 局限与风险

专辑十条目录沿用现有归档，技术说明依据教材的指定章节。这里没有逐篇重读公众号，也未覆盖教材的完整运动规划章节。算出末端位姿还不能断定轨迹无碰撞。

## 关联页面

- [configuration-space](../concepts/configuration-space.md)
- [spatial-twist-wrench-poe](../formalizations/spatial-twist-wrench-poe.md)
- [homogeneous-coordinates-transform](../formalizations/homogeneous-coordinates-transform.md)
- [lie-group-rigid-body-motions](../formalizations/lie-group-rigid-body-motions.md)
- [forward-kinematics](../formalizations/forward-kinematics.md)

## 参考来源

教材依据见[Lynch 与 Park 2017 年预印本，章节核对记录](../../sources/papers/modern_robotics_textbook.md)

- [专辑目录 raw](../../sources/raw/wechat_modern_robotics_album_4521219024549937157.md)
- [抓取 JSON 清单](../../sources/raw/wechat_modern_robotics_album_4521219024549937157.json)

## 推荐继续阅读

- [Modern Robotics 在线 PDF](https://hades.mech.northwestern.edu/images/7/7f/MR.pdf)
- [运动控制路线](../../roadmap/motion-control.md)
