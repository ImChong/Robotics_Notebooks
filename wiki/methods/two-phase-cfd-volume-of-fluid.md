---
type: method
status: complete
updated: 2026-12-15
tags: [cfd, simulation, multiphase, vof, numerical-methods]
summary: "以不可压缩气泡为例，说明固定网格几何 VOF 的相通量、毛细力与压力耦合，以及三层验证。以官方源码和原始基准核对。"
sources:
  - ../../sources/repos/basilisk-geometric-vof.md
  - ../../sources/papers/hysing-rising-bubble-benchmark.md
  - ../../sources/blogs/wechat_freedof_two_phase_cfd_2026-12-05.md
related:
  - ./engineering-simulation-workflow.md
  - ../overview/cae-cfd-agent-skills-landscape.md
  - ../concepts/simulation-evaluation-infrastructure.md
original:
  - ../../sources/repos/basilisk-geometric-vof.md
  - ../../sources/papers/hysing-rising-bubble-benchmark.md
---

# Two-Phase CFD with Volume of Fluid | 用 VOF 求解气液两相流

## 一句话定义

VOF 在固定网格上记录每个单元的气相或液相体积分数，用跨面的相体积通量推进界面，并与速度、压力及表面张力耦合。本文约定存的是气相体积分数。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CFD | Computational Fluid Dynamics | 数值求解流动 |
| VOF | Volume of Fluid | 用单元体积分数表示界面 |
| PLIC | Piecewise Linear Interface Calculation | 混合单元内用直线或平面重构界面 |
| CSF | Continuum Surface Force | 将表面张力作为界面附近体积力离散 |
| CFL | Courant–Friedrichs–Lewy | 对流推进的时间步约束 |

本文依据 Basilisk 的几何 VOF 实现和 Hysing 等的气泡基准。引发整理的自由度教程保留在参考来源。

## 为什么重要

要验证盛液容器、倾倒或搅动仿真，画面看起来像水并不足够。先在小算例核实相体积收支、静态力平衡及界面运动，才能判断问题出在场景、数值离散还是物理模型。

## 主要技术路线（核心原理）

- 研究气泡形状和泡内外流动时可解析界面；仅关心大批小气泡的统计轨迹或平均相含量时，应考虑离散气泡或双流体模型。界面分辨和湍流分辨是两项不同选择。
- 单流体写法在全域共用一套随位置变化的速度和压力场；它并不假设整个气泡内外速度一致。单元体积分数给出混合密度；PLIC 需要邻域给出的法向以及本单元的体积匹配，单个比例无法确定界面方向。
- 用相通量推进体积分数，并让质量和动量离散使用相容通量；更新物性和曲率后用压力修正面通量。压力梯度与毛细项需用相容位置、算子和密度权重，否则静止状态可能产生寄生流。即使算子配平，曲率误差仍会产生残余力。
- 显式毛细时间步随网格宽度的 3/2 次方变化。减半网格宽度时，上限约为原来的 0.354；还需同时遵守求解器的对流与黏性等限制。

```mermaid
flowchart LR
    initial["初值、边界与不可压缩面通量"] --> dt["选择对流和毛细时间步"]
    dt --> plic["用邻域法向做 PLIC 重构"]
    plic --> adv["按面通量输运相体积"]
    adv --> prop["更新物性、界面曲率与毛细力"]
    prop --> mom["动量预测与压力修正"]
    mom --> inspect["检查体积、有界性、面通量及形状"]
    inspect --> dt
```

## 工程实践

| 验证层 | 工况 | 观察量 |
|---|---|---|
| 纯输运 | 周期平移或可逆变形，速度外给 | 相体积收支、体积分数越界、形状误差 |
| 静止界面 | 无重力圆柱截面或球体 | 内外压差、最大寄生速度、相体积；二维圆形是圆柱截面，不能套球体曲率 |
| 完整耦合 | Hysing Case 1，二维气泡在液柱中上升 | 圆度、竖直质心及平均上升速度的时间曲线，并对网格和步长分别做收敛检查 |

在半径 1 mm、表面张力 0.072 N/m 的演算中，二维圆柱截面压差为 72 Pa，三维球泡为 144 Pa；仅是杨–拉普拉斯解析值。这些数不是求解器输出。Hysing Case 1 的 TP2D 数值参考包括最小圆度 0.9013、峰值上升速度 0.2417、末时刻质心高度 1.0813；它们不是实验真值，也不适用于三维或不同边界设置。未运行 CFD。

### 静态液滴测试源码时序

下面按 Basilisk 的 `src/test/spurious.c` 及其 include 核对测例入口。相通量与动量相容版本由对应求解器模块选择。

```mermaid
sequenceDiagram
  participant T as spurious.c / main
  participant E as Basilisk 事件循环
  participant V as two-phase / VOF
  participant N as centered / tension
  T->>E: 初始化物性、网格和求解器
  E->>V: init 初始化体积分数
  loop 运行时步
    E->>V: 推进体积分数
    E->>N: 曲率作用与面速度压力修正
    E->>T: logfile 统计寄生速度与界面误差
  end
```

## 局限与风险

- 无相变、恒物性和不可压缩是假设。深水膨胀、传热、溶解、润湿及界面污染可能改变结论。固定网格允许拓扑变化，不代表未被分辨的薄液膜或破碎尺度已算准。
- 比较曲线前区分 Hysing 的 Case 1 与 Case 2；后者在薄丝破裂及拓扑变化之后出现求解器分歧。自由度教程留存到 §6.1。当前正文以 Basilisk 代码和 Hysing 公开原始基准为依据。

## 关联页面

- [工程仿真建模与验证流程](./engineering-simulation-workflow.md)：以算例隔离迭代、时间步、网格与物理模型误差。
- [CAE / CFD 代理工具与技能项目总览](../overview/cae-cfd-agent-skills-landscape.md)：选工具之后仍需独立验收求解结果。
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)：保存输入、基准曲线与版本，使回归检查可追溯。

## 参考来源

- [Hysing 等：二维上升气泡的定量计算基准](../../sources/papers/hysing-rising-bubble-benchmark.md)

- [Basilisk 几何 VOF 与静态液滴测试](../../sources/repos/basilisk-geometric-vof.md)

- [自由度FreeDof 教程归档（未通读）](../../sources/blogs/wechat_freedof_two_phase_cfd_2026-12-05.md)
- [Hysing 等，二维上升气泡基准](https://doi.org/10.1002/fld.1934)

## 推荐继续阅读

- [Featflow 原始基准数据](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/bubble/bubble_reference.html)：下载时间序列比较，不只对照峰值。
- [Basilisk 的静态液滴测试](https://basilisk.fr/src/test/spurious.c)：观察界面曲率、毛细力和压力离散对寄生流的影响。
