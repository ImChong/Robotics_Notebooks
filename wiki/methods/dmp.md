---
type: method
tags: [control, manipulation, primitives, imitation-learning]
status: complete
updated: 2026-12-10
summary: "动态运动基元（DMP）通过二阶微分方程描述运动轨迹，具有空间伸缩不变性和时域缩放特性，是轨迹级模仿学习的经典工具。"
original: ../../sources/papers/imitation_learning.md
sources:
  - ../../sources/papers/imitation_learning.md
related:
  - ./imitation-learning.md
  - ./behavior-cloning.md
---

# Dynamic Movement Primitives (DMP)

**DMP** 是一种用于轨迹建模和控制的方法。它将复杂的运动路径表示为一个非线性动力学系统，其核心是一个受迫振荡器，可以通过调整参数来改变运动的速度和目标位置，而不需要重新规划。

## 一句话定义

**Dynamic Movement Primitives (DMP)**：动态运动基元（DMP）通过二阶微分方程描述运动轨迹，具有空间伸缩不变性和时域缩放特性，是轨迹级模仿学习的经典工具。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DMP | Dynamic Movement Primitives | 用动力学方程编码可调轨迹的运动基元 |

## 为什么重要

- **研究与工程定位：** 动态运动基元（DMP）通过二阶微分方程描述运动轨迹，具有空间伸缩不变性和时域缩放特性，是轨迹级模仿学习的经典工具。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

动态运动基元（DMP）通过二阶微分方程描述运动轨迹，具有空间伸缩不变性和时域缩放特性，是轨迹级模仿学习的经典工具。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 主要技术路线

```mermaid
flowchart LR
  CS["正则相位系统 s (控制时间尺度 tau)"] --> FF["非线性驱动项 f(s)<br/>(高斯核线性组合编码轨迹形状)"]
  G["目标位置 g (可在线缩放平移)"] --> ATT["二阶弹簧阻尼吸引子<br/>alpha_y(beta_y(g-y) - dy)"]
  FF --> ODE["加速度 ddy 积分 -> y, dy"]
  ATT --> ODE
  ODE -->|"状态反馈"| ATT
```

DMP 将轨迹建模为如下二阶微分方程：
$$ \tau^2 \ddot{y} = \alpha_y (\beta_y (g - y) - \dot{y}) + f(s) $$
其中：
- $g$ 是目标位置（Goal）。
- $y$ 是当前位置。
- $f(s)$ 是一个可学习的非线性驱动项，通常由一组基函数（如高斯核）线性组合而成。

## 核心优势

1. **目标自适应**：改变 $g$ 的值，系统会自动平滑地向新目标收敛。
2. **时域缩放**：通过改变时间常数 $\tau$，可以随心所欲地加快或放慢动作。
3. **空间不变性**：平移或缩放起始点和终点，动作的整体轮廓保持不变。

它是实现多任务[全身协调控制](../concepts/whole-body-coordination.md)的一种轻量化轨迹表示方式。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Imitation Learning (模仿学习)](./imitation-learning.md)
- [Behavior Cloning](./behavior-cloning.md)

## 参考来源

- Ijspeert, A. J., et al. (2013). *Dynamical movement primitives: Learning attractor models for motor behaviors*.
- [imitation_learning](../../sources/papers/imitation_learning.md)

## 继续阅读

- [imitation-learning](./imitation-learning.md)
- [behavior-cloning](./behavior-cloning.md)
