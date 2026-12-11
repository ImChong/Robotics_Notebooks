---
type: method
tags:
  - control
  - fuzzy-logic
  - rule-based
  - nonlinear-control
status: complete
updated: 2026-12-12
summary: "规则驱动的非线性控制，适合难建模非标设备。"
related:
  - ../overview/robot-control-paradigm-ml-driven-control.md
  - ./pid-control.md
original:
  - ../../sources/sites/mathworks-fuzzy-inference-process.md
sources:
  - ../../sources/sites/mathworks-fuzzy-inference-process.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
---


# Fuzzy Logic Control（模糊逻辑控制）

模糊逻辑控制：将操作经验编码为 If-Then 模糊规则，经模糊推理与去模糊得到控制量，无需精确动力学方程。

## 一句话定义

> 模糊逻辑控制：将操作经验编码为 If-Then 模糊规则，经模糊推理与去模糊得到控制量，无需精确动力学方程。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FLC | Fuzzy Logic Control | 模糊逻辑控制 |
| MF | Membership Function | 隶属度函数 |
| Defuzz | Defuzzification | 模糊输出转 crisp |

## 为什么重要

老师傅经验难以公式化时，模糊规则是 **可解释** 的折中。

## 核心原理

Mamdani 流程先把测量值映射为 0–1 的多个隶属度；合成各条规则的前件（例如 min-AND）后，以蕴含算子裁切或缩放后件，再跨规则聚合并去模糊。重心只是可选方法。

例：若两条规则的激活强度为 0.25／0.75，零阶 Sugeno 后件为 −0.2／0.6，则加权平均输出为 0.4，而非选出一条获胜规则。

```mermaid
flowchart LR
  A["归一化测量与参考"] --> B["隶属度与规则强度"]
  B --> C{"后件类型"}
  C -->|Mamdani| D["后件集合聚合与去模糊"]
  C -->|Sugeno| E["常数或线性后件加权"]
  D --> F["有界输出"]
  E --> F
```

## 工程实践

先用归一化且限幅的传感器误差扫过整个输入网格，检查规则覆盖、输出边界及连续性；明确无规则激活与输入超量程时的回退。可用 Fuzzy Logic Toolbox 对照单点的隶属度和规则强度；本次未运行。

## 主要技术路线

- **Mamdani**：规则后件是对应语言标签的模糊集合；聚合后需去模糊。
- **Sugeno**：后件是常数或输入的线性函数，常用激活强度加权平均，避免对聚合集合做面积积分。
- **闭环增益调度**：模糊系统也可仅输出受限的增益修正；需另外验证稳定性和切换。

## 局限与风险

规则数随变量和分区数增长。平滑的输入输出映射不等于闭环稳定；覆盖不足可能使加权平均的分母为零。隶属度也不是故障概率。

## 关联页面

- [modeling-and-solving-for-control](../concepts/modeling-and-solving-for-control.md)
- [PID Control](./pid-control.md)
- [ML-driven Control Paradigm](../overview/robot-control-paradigm-ml-driven-control.md)

## 参考来源

- [原厂文档与核对记录](../../sources/sites/mathworks-fuzzy-inference-process.md)。

- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>

