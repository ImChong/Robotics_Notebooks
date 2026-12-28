---
type: entity
project_id: tensoraxiom
project: https://www.tensorworld.com/blog/axiom/v1.0/
institution: 物原科技（TensorWorld）
tags: [simulation, physics, neural-operator, engineering, foundation-models]
status: complete
updated: 2026-12-28
summary: "物原科技 TensorAxiom 以八类物理方程的合成仿真监督做统一预训练，再针对任务微调并预测物理场；官方报告覆盖 12 个领域 30 项评测，但尚非公开零样本求解器。"
original:
  - ../../sources/blogs/tensorworld-tensoraxiom.md
sources:
  - ../../sources/blogs/tensorworld-tensoraxiom.md
related:
  - ./tensororbit.md
  - ../methods/engineering-simulation-workflow.md
  - ../methods/cfd-simulation-knowledge-tree.md
---

# TensorAxiom：面向多物理领域的基础模型 | Learning the Foundations of the Physical World

## 一句话定义

物原科技（TensorWorld）2026-12-23 发布的物理场代理模型：以多种基础控制方程生成模拟监督，在共享权重上预训练，再用具体任务数据微调，近似传统求解器的场解。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PDE | Partial Differential Equation | 偏微分方程，描述物理场及其演化 |
| CFD | Computational Fluid Dynamics | 计算流体力学 |
| FEA | Finite Element Analysis | 有限元分析 |
| CAD | Computer-Aided Design | 计算机辅助设计 |
| PCB | Printed Circuit Board | 印制电路板 |
| MAE | Mean Absolute Error | 绝对误差的平均值 |

## 核心信息

| 项目 | 核查结果 |
|---|---|
| 机构 | 物原科技（TensorWorld） |
| 发布资料 | [官方技术报告 v1.0](https://www.tensorworld.com/blog/axiom/v1.0/) |
| 预训练规模 | 团队披露超过 1 亿条模拟样本、超过 100 万种三维几何；不是公开数据集规模 |
| 下游评测 | 12 个领域、30 项任务，共 53,986 样本（44,130 训练、9,856 测试） |
| 开放材料 | 技术报告、场预测对比展示、公开图表数值和数据出处；未核实可下载 TensorAxiom 代码、权重或预训练数据 |

## 为什么重要

机器人运动仿真通常关心关节运动和接触，工业仿真还关心流动、传热、弹性变形乃至电磁场。共享预训练有望减少每个物理场任务从头拟合的样本成本。但预测场接近数值参考解，不等同于满足机器人接触动力学、稳定积分或真实工况要求。

## 核心机制与流程

官方报告将演进分成三个维度：Transolver 将网格状态聚合到物理词元并映回网格；GeoPT 在不同几何和输运条件上预训练；TensorAxiom 扩展控制方程本身。八种预训练方程族包括输运、扩散、泊松/拉普拉斯、波动、线弹性、斯托克斯流、线性介质麦克斯韦、反应–扩散。它们是作者选择的物理机制，不是已证明完备的公理集合。

下游 Physics Prompt 由几何网格、逐点初值/边值/源项等动力学配置、对应基础方程的可学习词元构成。使用具体任务的数据选择提示、微调共享预训练权重，再输入新几何与工况预测速度、压力、温度、位移或应力等场。物理提示并非简单自然语言提示，当前未证明无需适配即可求解任意组合 PDE。

```mermaid
flowchart LR
  A["八类控制方程"] --> D["合成物理场训练样本"]
  B["几何与材料条件"] --> D
  C["初值、边值、系数与源项"] --> D
  D --> E["物理词元与共享预训练"]
  E --> F["任务提示与少样本微调"]
  G["新网格与工况"] --> H["任务场预测"]
  F --> H
  H --> I["提取工程指标"]
  I --> J["改设计或候选方案"]
  J --> G
  I --> K["独立高保真求解与实物校核"]
```

## 评测与证据

以下均为 [公司官方技术报告](https://www.tensorworld.com/blog/axiom/v1.0/#applications-industry-level-precision) 所报，不是第三方独立验证。重算页面内嵌 `benchmarks` JSON 的 30 项相对 L2 误差：

| 口径 | Scratch | GeoPT | TensorAxiom |
|---|---:|---:|---:|
| 30 项任务误差中位数 | 0.074988 | 0.062832 | 0.048601 |
| 相对 Scratch 的逐任务降幅中位数 | 0% | 21.82% | 39.30% |
| RoboCFD-4D：前三帧体积速度，Val68 | 0.117641 | 0.112806 | 0.094898 |
| PET-Grasp：瓶体 von Mises 应力 | 0.1192 | 0.0832 | 0.0626 |

30/30 项 TensorAxiom 误差低于这两个对照。39.30% 是逐任务降幅取中位数，而非两个误差中位数相除，也不是统一工业公差或操作成功率。RoboCFD-4D 的 216/68 样本和 PET-Grasp 的 8,000/2,000 样本口径来自官方数据出处页。

- **效率：** §4.3 展示 8×H100 推理 45.25 秒，对照 DrivAerML 原论文典型 OpenFOAM 耗时约 40 小时、1,536 CPU 核。计算硬件不同，且未计模型训练/微调成本，不能解释为同硬件普遍提速 1,000 倍。
- **实物测量：** §4.4 PCB 热成像案例，用同一张热像部分区域校准，在留出的 1,292 测点测试，报告 MAE 0.072 °C、峰值温差低于 0.05 °C；不代表新样机或新工况达到此精度。
- **设计闭环：** §5 由 GPT Astra 与 CAD 框架提出设计，TensorAxiom 回传指标，10 项任务优化均在 20 分钟内（官方计时）。汽车预测压差阻力降 16.19%，另以 OpenFOAM 计算总阻力降 14.89%，是不同指标。汽车及翼型风洞展示缺少公开完整重复统计；挂钩开口图像变化量 29.26→12.57 px，约降 57%，并非直接标定的毫米位移。优化时间不包括制造、测量或模型预训练。

## 与其他工作对比

[TensorOrbit](tensororbit.md) 侧重动作条件交互观测预测和控制程序迭代；TensorAxiom 面向几何、工况与方程族条件下的物理场预测，官方称它是 TensorOrbit 的底层技术之一。相对经典 CFD/FEA，后者适合在既有数值解监督下替代部分昂贵的迭代，而不宜直接取代接触求解器或安全认证。

## 工程实践

选型时固定材料、单位、输入边界、参考求解器和目标量，分开记录任务微调预算、推理时间、工况外误差与守恒/边界误差。以近似场缩小设计候选集合，高保真求解和实际测量复核最终候选。用于策略训练还需独立验证接触、稳定积分、长时间滚动及控制时序，不能以单帧场误差代替闭环验收。

### 源码运行时序图

**不适用。** 公开报告提供技术正文、交互回放、申请访问入口，未确认 TensorAxiom 训练、推理或部署源码；上述流程图为报告所述数据与任务流程，不把网页展示脚本当模型运行时。

## 局限与风险

- 官方 §6.2 明确目前需下游专用数据微调，零样本多物理求解是后续目标，发布不代表任意 PDE 均可可靠求解。
- 1 亿以上训练样本的具体分布、训练开销、模型参数量和推理入口没有完整披露。公开的个别下游数据不等于全部预训练数据或可复现模型。
- 30 项基准的物理量、来源及测试定义不同；误差统计、速度和实测均为厂商报告，未独立复跑。
- 学习式代理不保证守恒、接触、稳定积分或分布外工况正确。

## 结论

值得关注的是将不同控制方程的模拟监督压进共享预训练。当前证据支持具体任务微调后的跨领域场拟合；工程交付仍要用独立高保真数值解与实物试验把关。

## 关联页面

- [TensorOrbit：动作条件世界模拟器](tensororbit.md)
- [工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)
- [CFD 仿真知识树](../methods/cfd-simulation-knowledge-tree.md)
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)

## 参考来源

- [TensorWorld 官方技术报告 v1.0 与数据口径核对](../../sources/blogs/tensorworld-tensoraxiom.md)

## 推荐继续阅读

- [GeoPT](https://arxiv.org/abs/2602.20399)：输运模拟监督的前序预训练工作。
- [Transolver](https://arxiv.org/abs/2402.02366)：物理词元前序方法。
