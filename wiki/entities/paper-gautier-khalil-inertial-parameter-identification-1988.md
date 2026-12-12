---
type: entity
tags:
  - paper
  - system-identification
  - base-parameters
  - sim2real
status: complete
updated: 2026-10-06
venue: "CDC 1988"
related:
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/freedof_sim2real_02_gautier-khalil-inertial-parameter-identification-1988.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "提出机器人惯性参数基参数（base parameters）概念：部分参数只能成组辨识。"
original:
  - ../../sources/papers/last500-20261212-rank-311.md
---

# On the identification of the inertial parameters of robots

**On the identification of the inertial parameters of robots**（CDC 1988）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[02/44]**，归类 **系统辨识**。

## 一句话定义

提出机器人惯性参数基参数（base parameters）概念：部分参数只能成组辨识。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SysID | System Identification | 系统辨识 |
| QR | QR decomposition | 矩阵分解求基参数 |
| DOF | Degrees of Freedom | 自由度 |

## 工程实践

设计辨识激励需查可辨识参数组合和数据矩阵，不可仅凭拟合残差声称参数唯一；文中仿真示例不等于整机验证。

## 局限与风险

设计辨识激励需查可辨识参数组合和数据矩阵，不可仅凭拟合残差声称参数唯一；文中仿真示例不等于整机验证。

## 为什么重要

- FreeDof 文内强调 PD 增益与惯量退化方向，其理论根源在基参数与可辨识性分析。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **系统辨识** 节点。
- 开源结论：**不适用**（步骤 2.5，2026-09-20）。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | CDC 1988 |
| **文内章节** | 系统辨识 |
| **要点** | 通过 QR 分解等线性代数工具找出动力学回归矩阵的基，避免对不可辨识参数做无意义估计。 |
| **开源** | **不适用** |

### 方法流程图

```mermaid
flowchart LR
    A["构建机器人动力学线性回归矩阵"] --> B["QR 分解分析矩阵秩亏结构"]
    B --> C["消去不可辨识组合提取基参数 (Base Parameters)"]
    C --> D["进行良态惯性参数辨识"]
```

## 源码运行时序图

**不适用（不适用）** — 经典文献或策展资源，无可运行官方代码仓。


## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [02/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是用 QR 分解找出动力学回归矩阵的基，对应证据是**秩亏结构与基参数集的推导**，属理论性结论；文内数值验证按 1988 年机型规模。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **系统辨识**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 「哪些参数只能成组辨识」是结构性结论、与机型无关；但具体的可辨识性数值条件随机型与激励轨迹而变，须自行核算。 |
| **开源状态** | **不适用** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**读 PACE 退化方向解析前，先读此文可理解「秩亏不是数值 bug 而是结构问题」。**

1. 文内角色：系统辨识 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：通过 QR 分解等线性代数工具找出动力学回归矩阵的基，避免对不可辨识参数做无意义估计。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Sim2Real Joint SysID Experiment Design（关节动力学辨识实验设计）](../methods/sim2real-joint-sysid-experiment-design.md)：该文提出的惯性基参数与矩阵秩亏分析，是判断关节动力学系统辨识结构可辨识性并设计分级实验的理论根源。
- [Joint Actuator Parameter Identification（关节执行器参数辨识）](../methods/joint-actuator-parameter-identification.md)：该文通过 QR 分解确定只能成组辨识的惯性基参数，避免对不可辨识的连杆与关节执行器惯量参数做无意义回归。

## 参考来源

- [freedof_sim2real_02_gautier-khalil-inertial-parameter-identification-1988.md](../../sources/papers/freedof_sim2real_02_gautier-khalil-inertial-parameter-identification-1988.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)

## 推荐继续阅读

- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)


## 一手证据核对：1988 CDC 原版页 2264–2268、§§7–8

能量定理得到对惯性与摩擦参数线性的模型；两转动关节速度成比例时，两列能量增量不独立，参数无法分别识别。

设计辨识激励需查可辨识参数组合和数据矩阵，不可仅凭拟合残差声称参数唯一；文中仿真示例不等于整机验证。

- [原文核对归档](../../sources/papers/last500-20261212-rank-311.md)。
