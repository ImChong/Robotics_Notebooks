---
type: entity
project_id: pinocchio-sii-2019
doi: "10.1109/SII.2019.8700380"
venue: "IEEE/SICE SII 2019"
tags: [paper, robotics, kinematics, manipulation]
status: complete
updated: 2026-12-14
related:
  - ../methods/robotic-manipulation-systems.md
  - ../methods/newtons-method.md
  - ../entities/pinocchio.md
original:
  - ../../sources/papers/pinocchio-sii-2019.md
sources:
  - ../../sources/papers/pinocchio-sii-2019.md
summary: "把递归刚体动力学及其解析导数封装成可供控制、规划和仿真调用的库。"
---

# Pinocchio C++ 库：刚体动力学算法与解析导数 | The Pinocchio C++ library: A fast and flexible implementation of rigid body dynamics algorithms and their analytical derivatives

## 一句话定义

把递归刚体动力学及其解析导数封装成可供控制、规划和仿真调用的库。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| IK | Inverse Kinematics | 从任务目标求关节配置或局部运动 |
| FK | Forward Kinematics | 用当前关节配置计算位姿 |

## 为什么重要

先区分求解器输出、关节控制参考与完整的闭环执行；它们的误差和实时性不能用一个指标替代。

## 核心机制与方法

设计将 Model 与 Data 分离，并用 CRTP 与关节类型 variant 兼顾编译期优化和运行期模型选择。标准递归量包括逆动力学 RNEA、正动力学 ABA 与质量矩阵 CRBA；解析导数面向反复调用动力学与梯度的应用。

图为阅读框架，不代表原文发布了可运行实现。

```mermaid
flowchart LR
    A["构建模型与缓存"] --> B
    B["调用递归动力学"] --> C
    C["解析导数与模型专用代码"] --> D
    D["供优化和控制使用"]
```

## 评测与对比

§V 在 8 套模型上用随机输入做计算微基准，并和 RBDL 在两种代表模型上对比；解析导数和有限差分的比较是单项算法耗时，不是端到端控制延迟。论文里的 Python 例子是 Atlas 逆动力学，不是当前仓库里的 IK 示例。

## 工程实践

优化器接库时固定模型和坐标约定，分别对位置/速度导数做有限差分抽检；不要以单次 RNEA 延迟替代优化器迭代时延。

## 局限与风险

本页按归档注明的核对范围收录；不把相邻工作或现代代码版本的验证归给原文。

## 结论

把递归刚体动力学及其解析导数封装成可供控制、规划和仿真调用的库。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [牛顿法](../methods/newtons-method.md)
- [相关技术条目](../entities/pinocchio.md)

## 参考来源

- [书目与核对范围](../../sources/papers/pinocchio-sii-2019.md)

## 推荐继续阅读

- [逆运动学：解析、雅可比与冗余](../formalizations/inverse-kinematics.md)
