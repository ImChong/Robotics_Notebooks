---
type: entity
tags:
  - paper
  - system-identification
  - differentiable-simulation
  - locomotion
status: complete
updated: 2027-01-02
arxiv: "2508.04696"
related:
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/freedof_sim2real_07_kovalev-differentiable-simulation-locomotion-sysid.md
sources:
  - ../../sources/papers/freedof_sim2real_07_kovalev-differentiable-simulation-locomotion-sysid.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "用可微仿真梯度替代纯采样优化，在高维参数空间做精确 locomotion SysID。"
authors:
  - "Vyacheslav Kovalev"
  - "Ekaterina Chaikovskaia"
  - "Egor Davydenko"
  - "Roman Gorbachev"
---

# Achieving precise and reliable locomotion with differentiable simulation-based system identification

**Achieving precise and reliable locomotion with differentiable simulation-based system identification**（[arXiv:2508.04696](https://arxiv.org/abs/2508.04696)）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[07/44]**，归类 **系统辨识**。

> 署名核对（2027-01-02）：[arXiv:2508.04696v1 作者元数据](https://arxiv.org/abs/2508.04696v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

用可微仿真梯度替代纯采样优化，在高维参数空间做精确 locomotion SysID。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SysID | System Identification | 系统辨识 |
| Sim2Real | Simulation to Real | 仿真到真机 |
| IROS | Intelligent Robots and Systems | IEEE 机器人旗舰会 |

## 为什么重要

- 文内「可微仿真做辨识」代表，与伴随敏感度分析同数学脉络。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **系统辨识** 节点。
- 开源结论：**待核实**（步骤 2.5，2026-09-20）。

## 流程总览

```mermaid
flowchart TD
    A["真机电机固定在桌面，负载为已知质量与惯量的杆"] --> B["傅里叶模态叠加生成期望速度，裁剪到电机最大速度后积分得期望角度 a = qdes"]
    B --> C["PD 控制器（Kp=20, Kd=1）驱动真机电机"]
    C --> D["记录真实状态序列 s = [q, v]，重采样到 1 ms"]
    D --> E["轨迹按长度 N=4 分段"]
    E --> F["MJX 可微仿真：显式 Euler 积分，逐段滚动预测 s'"]
    F --> G["最小化仿真与真实状态的平方误差，梯度下降更新 MuJoCo 电机参数 z（armature、frictionloss、damping）"]
    G --> F
    G --> H["辨识后的机器人 MuJoCo 模型"]
    H --> I["LeggedGym 中训练行走策略（内置奖励，无随机化）"]
    I --> J["真机部署并与基线模型训练的策略对比"]
```

图依据：论文 §III 问题定义（式 1–3）、§IV 方法 A–D / Fig.1、Fig.2。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | IROS 2025 |
| **文内章节** | 系统辨识 |
| **要点** | 可微物理引擎 + 梯度优化拟合真机轨迹。 |
| **开源** | **待核实** |


## 源码运行时序图

**不适用（待核实）** — 截至 2026-09-20 以项目页/论文 Code availability 为准；入库未核验可运行入口。


## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [07/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是「可微物理引擎 + 梯度优化拟合真机轨迹」，对应证据是梯度优化后仿真轨迹对真机轨迹的拟合误差，以及与非可微基线辨识法的对比。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **系统辨识**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 可微引擎的梯度质量依赖接触模型的平滑化处理；换引擎 / 换平滑参数，结论会变。 |
| **开源状态** | **待核实** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**当参数维度高且仿真可微时，梯度法可显著降低辨识样本与迭代成本。**

1. 文内角色：系统辨识 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：可微物理引擎 + 梯度优化拟合真机轨迹。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 局限与风险

表 I 实机同命令比较，平均位置漂移 1.13→0.16 m、航向偏差 109°→27°，指令方向位移 1.12→1.64 m。三个指标不可换算为成功率。

## 工程实践

需对齐测量状态序列、模型参数和控制频率。状态轨迹上的预测改善与重训策略真机改善是两个验证阶段；其他硬件仍需要独立验证参数能否从同样观测中识别。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Joint Actuator Parameter Identification（关节执行器参数辨识）](../methods/joint-actuator-parameter-identification.md)：该工作利用 MJX 可微仿真梯度直接辨识真实电机在 MuJoCo 中的转子惯量、摩擦与阻尼参数。
- [Locomotion](../tasks/locomotion.md)：辨识得到的动力学模型用于在 LeggedGym 中训练行走策略并在真机上验证，直接服务于腿式运动控制的高保真迁移。

## 参考来源

- [freedof_sim2real_07_kovalev-differentiable-simulation-locomotion-sysid.md](../../sources/papers/freedof_sim2real_07_kovalev-differentiable-simulation-locomotion-sysid.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)
- [arXiv PDF](https://arxiv.org/pdf/2508.04696)：已通读方法部分（实验与附录以略读为准）：§I 引言、§III 问题定义、§IV 方法 A–D

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2508.04696)
- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
