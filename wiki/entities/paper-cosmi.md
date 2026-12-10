---
type: entity
tags: [human-object-interaction, human-motion, diffusion, dataset, generative-model]
status: complete
updated: 2026-12-10
project_id: cosmi
arxiv: "2610.03252"
project: https://ptrvilya.github.io/cosmi/
code: https://github.com/ptrvilya/cosmi
summary: "COSMI 从单物体交互捕获组合出多物体动作数据，再用共享对象槽位的文本条件扩散 Transformer 生成 1–5 个物体的人体交互。"
related:
  - ../methods/diffusion-motion-generation.md
  - ./dataset-form-hoi.md
  - ./paper-hoi-retarget.md
  - ./omomo-dataset.md
sources:
  - ../../sources/papers/cosmi_arxiv_2610_03252.md
  - ../../sources/sites/cosmi-project-page.md
  - ../../sources/repos/cosmi.md
original: ../../sources/papers/cosmi_arxiv_2610_03252.md
---

# COSMI：多物体人–物交互的组合式合成

COSMI（COmpositional Synthesis of Multi-object Interactions）从已有单物体交互动作中组合多物体序列，并以文本条件扩散 Transformer 生成人体与对象的同步运动。

## 一句话定义

**COSMI：多物体人–物交互的组合式合成**：COSMI 从单物体交互捕获组合出多物体动作数据，再用共享对象槽位的文本条件扩散 Transformer 生成 1–5 个物体的人体交互。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| COSMI | COmpositional Synthesis of Multi-object Interactions | 本文的数据组合流程与多物体动作生成模型 |
| HOI | Human-Object Interaction | 人体与一个或多个物体之间的动作和接触 |
| SMPL-X | Skinned Multi-Person Linear Model with eXpressive hands | 论文使用的人体参数化模型，覆盖身体与手部姿态 |
| DDPM | Denoising Diffusion Probabilistic Models | COSMI 训练和采样所用的扩散框架 |
| CLIP | Contrastive Language-Image Pre-training | 编码文本提示词，并将词语与对象条件关联 |

## 为什么重要

现有捕获数据通常记录单物体交互，而日常动作常同时涉及多个物体。直接采集所有对象组合成本很高。COSMI 将“组合数据”作为扩大训练覆盖面的途径，再用可变数量对象的统一生成器学习组合动作；因此它同时触及数据扩增、语言条件动作生成和接触合理性，而不只是在推理阶段拼接已有动作。

## 数据组合与生成方法

### 数据集构建

论文以 GRAB、BEHAVE、InterCap、OMOMO、ARCTIC 和 AMASS 等数据为输入，并统一到 30 fps 的 SMPL-X 人体表示。流程大致为：

1. 按接触与姿态规则切出持续的原子交互片段，并把物体轨迹表示在执行交互的身体关节坐标系中。
2. 用 Qwen3 为片段补充交互动词、对象与动作语义；镜像单手或单脚片段，以缓解原始捕获中右侧动作偏多的问题。
3. 按身体部位和语义兼容关系组合片段，再检查物体接触、自碰撞及物体间穿透；通过筛选的组合可继续作为后续组合的目标。

论文报告 221,677 条序列（摘要约写 222k）、275.4 小时、59 名受试者和 36 个对象，其中 7 个是可动对象；每段最多含 5 个对象。作者报告镜像后左右手交互比例约为 49/51。

```mermaid
flowchart TD
  source["单物体捕获数据"] --> extract["接触规则提取原子片段"]
  extract --> annotation["Qwen3 语义标注与左右镜像"]
  annotation --> compose["语义兼容与几何检查后组合"]
  compose --> dataset["多对象交互训练序列"]
  dataset --> model["共享槽位扩散 Transformer"]
  model --> guidance["采样末段接触一致性引导"]
  guidance --> output["同步人体与对象动作"]
```

### 单模型生成可变数量对象

模型以文本、人体和各对象的初始姿态、对象名称及几何特征为条件，在一个扩散 Transformer 中联合去噪人体与对象。每个窗口为 120 帧，即 30 fps 下的 4 秒。人体每帧一个 token，对象每 4 帧一个 token，以控制注意力计算量；对象槽位共享参数，因此对象数不绑定模型结构。

部位分配头预测对象由哪个身体关节驱动。被手持、穿戴或踢动的对象在驱动关节坐标系中解码；椅子这类由人体支撑、但不随身体部位运动的对象则保留绝对位姿。该区分让模型表达“手拿杯子”和“人坐在椅子上”这两类不同接触关系。

### 接触一致性引导

模型会预测手指—物体与脚—地面的接触分数，但预测分数和几何位置有时不一致。采样末段，作者对预测的干净样本做梯度修正，惩罚违反接触距离或支撑脚速度界限的情况；项目页展示的效果是缩小手指与物体之间的空隙，并让支撑脚停止滑动。

## 实验与评测

评测按组合划分数据，而不只按受试者划分：测试集约 35k 条序列，训练集约 187k 条；测试中包含一把训练未见的黑色椅子，以及五种未见过的动作—对象组合。指标覆盖文本对齐、接触准确率、足滑、动作平滑度、穿透和可动对象铰链误差。

在 1–5 对象的主基准中，COSMI 相比 MDM 与 PriorMDM 获得更好的文本对齐和接触准确率，并取得更低的铰链误差；未知椅子上的接触准确率优势尤其明显。消融实验显示，辅助损失影响最大，部位分配同时改善文本对齐与接触准确率；末段引导显著降低足滑和手物间隙，且没有损害其他指标。

## 与其他工作对比

| 对照对象 | 与 COSMI 的差异 |
|----------|----------------|
| MDM / PriorMDM（论文基线） | 通用文本条件人体动作扩散，不显式建模对象槽位与驱动部位；论文主基准中文本对齐、接触准确率与铰链误差均不及 COSMI |
| [OMOMO](./omomo-dataset.md) 等单物体捕获集 | COSMI 的输入之一；COSMI 并未新增真实录制，而是在其上做规则化组合扩到多物体 |
| [FORM-HOI](./dataset-form-hoi.md) | 真实多相机采集的人–物交互数据（CC BY 4.0）；COSMI 是组合合成数据，规模更大但不等于真实多物体录制 |
| [HOI-Retarget](./paper-hoi-retarget.md) | 解决人体 HOI → 人形机器人参考的重定向；COSMI 输出停留在 SMPL-X 人体层，二者可串联但评测口径不同 |

上表除 MDM / PriorMDM 外均为数据与流程层面的定性对比，没有共享评测协议。

## 结论

**一句话总判：COSMI 的主要价值在于把组合式数据构建、对象—身体部位绑定和采样期接触修正放进同一套可变对象数的人体交互生成流程。**

1. **扩数据靠可组合的动作局部性。** 其 22 万级序列来自既有捕获的规则化组合，不等于新增了同规模的真实多物体录制。
2. **对象槽位共享是可变对象数的关键。** 部位分配区分随身体运动的对象与支撑人体的对象，避免所有对象都采用同一种相对坐标假设。
3. **接触引导是采样期几何修正。** 它解决部分手物间隙与足滑问题，但论文明确指出手指精度仍低于专门的抓取合成方法。
4. **评测证明的是人体交互生成泛化。** 未见对象与未见组合测试支持组合泛化，不能直接推导为机器人策略或真机控制能力。
5. **当前仍无法复现官方实现。** 截至 2026-10-22，代码、模型与数据流水线在官方页面均标为待发布。

## 核心机制

COSMI 从单物体交互捕获组合出多物体动作数据，再用共享对象槽位的文本条件扩散 Transformer 生成 1–5 个物体的人体交互。

## 源码运行时序图

**不适用**：官方仓 `ptrvilya/cosmi` 截至本次核查仅放占位说明（will be released），尚无可执行训练或推理实现。

## 工程实践

- **适合作为动作数据生成/研究基线候选：** 关注可变对象数、交互组合和接触标签的人体运动生成任务。
- **机器人迁移需要额外步骤：** 先做目标机器人骨架重定向，再验证动力学可行性、接触时序、碰撞与控制器跟踪；论文评测对象是 SMPL-X 人体及物体轨迹，并非机器人执行。
- **许可证：** 仓库声明 MIT（见[仓库归档](../../sources/repos/cosmi.md)），仅覆盖仓库现有内容；组合数据派生自 GRAB、BEHAVE、InterCap、OMOMO、ARCTIC、AMASS，各上游数据集自有许可条款，组合序列能否再分发需按上游逐一核对。
- **复现状态：** 暂无官方可运行训练/推理实现，故源码运行时序图不适用。项目页链接仓库 README 表示代码、模型和数据流水线将发布，入库时尚未开放。

## 局限与风险

- 组合建立在“交互局部且可拆分”的假设上；烹饪、装配等依赖多阶段因果关系的活动尚未覆盖。
- 文本提示指定对象与动作，但不能精确控制人物路径或顺序动作时序。
- 组合数据受父片段质量和几何筛选规则约束；语义可行不自动等于真实世界的动力学可执行。
- 输出是人体与物体运动，不是机器人关节策略。真机落地还需重定向、物理验证和闭环控制。

## 关联页面

- [GMR: 通用动作重定向](../methods/motion-retargeting-gmr.md) — SMPL-X 多物体交互迁移到机器人前需骨架映射，再检查接触顺序、碰撞和物理跟踪。

- [基于扩散模型的运动生成](../methods/diffusion-motion-generation.md) — COSMI 属于文本条件人体运动生成，重点扩展到多个对象与接触约束。
- [FORM-HOI 数据集](./dataset-form-hoi.md) — 对照真实多视角人–物交互捕获数据与合成组合数据。
- [HOI-Retarget](./paper-hoi-retarget.md) — 参考将人体—物体交互动作映射到机器人本体的后续步骤。

## 参考来源

- [COSMI 论文来源归档](../../sources/papers/cosmi_arxiv_2610_03252.md)
- [COSMI 官方项目页来源归档](../../sources/sites/cosmi-project-page.md)
- [COSMI 官方仓库来源归档](../../sources/repos/cosmi.md)

## 推荐继续阅读

- [COSMI 项目页](https://ptrvilya.github.io/cosmi/) — 数据、生成演示与方法图。
- [COSMI arXiv HTML](https://arxiv.org/html/2610.03252v1) — 数据组合、网络结构、接触引导与实验细节。
