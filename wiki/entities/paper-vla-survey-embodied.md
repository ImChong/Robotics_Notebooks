---
type: entity
project_id: vla-survey-embodied
tags: ["paper", "survey", "vla", "embodied-ai", "hmi-papers", "cuhk", "university-of-bristol", "huawei"]
status: complete
updated: 2026-12-24
arxiv: "2405.14093"
doi: https://doi.org/10.1109/TNNLS.2025.3650584
project: https://github.com/yueen-ma/Awesome-VLA
venue: "IEEE TNNLS 2026 (vol. 37, no. 7, pp. 3031–3051)"
original: ../../sources/papers/ma-vla-survey-arxiv-2405-14093v8.md
summary: "VLA Survey（Ma et al.，arXiv:2405.14093v8 / IEEE TNNLS 2026；HMI P071）：将具身 VLA 研究拆为组件、低层控制策略与高层任务规划器三线，并梳理数据、仿真器与评测基准。"
related:
  - ../methods/vla.md
  - ../overview/vla-open-source-repro-landscape-2025.md
  - ./paper-openvla.md
  - ../methods/pi0-policy.md
  - ../entities/humanoid-motion-intelligence.md
  - ./paper-vla-lifecycle-survey-2611-18372.md
  - ./paper-vla-action-tokenization-survey.md
  - ../../roadmap/depth-vla.md
sources:
  - ../../sources/papers/ma-vla-survey-arxiv-2405-14093v8.md
  - ../../sources/papers/hmi_p071_vla-survey-embodied.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# VLA Survey（HMI P071）

**VLA Survey**（*A Survey on Vision-Language-Action Models for Embodied AI*，[arXiv:2405.14093v8](https://arxiv.org/abs/2405.14093v8)，v1 2024-05-23 → v8 2026-05-01；正式发表于 *IEEE TNNLS* 2026, vol. 37, no. 7, pp. 3031–3051）同时收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P071**（主分类：**世界模型、VLA与Agent**）。本页以作者 v8 全文与官方配套仓为依据编译，HMI 为历史策展入口。

## 一句话定义

系统梳理具身 VLA 的组件、低层控制策略、高层任务规划器与数据/评测资源（v8 共 54 页、786 篇参考文献），便于把「通才策略」主张拆成可比较的技术选择。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉语言动作模型，覆盖广义 VLA 与大参数 LVLA |
| LVLA | Large Vision-Language-Action Model | 基于大语言/多模态骨干的视觉语言动作模型 |
| VLM | Vision-Language Model | 常见视觉语言预训练主干 |
| PVR | Pretrained Visual Representation | 支撑策略感知的预训练视觉表征（§III-A2） |
| IL | Imitation Learning | 无显式奖励时的主训练范式之一 |
| RL | Reinforcement Learning | 奠定 MDP/POMDP 形式化与在线/离线优化基础 |
| OXE | Open X-Embodiment | 常用跨本体真机演示数据底座 |
| EQA | Embodied Question Answering | 具身问答基准（表 VII），需区分是否含主动探索 |
| TNNLS | IEEE Transactions on Neural Networks and Learning Systems | 论文正式录用发表期刊（2026, vol. 37, no. 7） |

## 为什么重要

- 视觉基础表示可以来自 CLIP、DINO 等预训练，语言编码与多模态对齐给出语义条件；动力学学习、世界模型和 RL 可以为数据生成、策略预训练或在线规划提供信号；推理和 policy steering 可以约束动作或生成中间目标。有的方法训练时用世界模型，部署时只保留策略；有的方法每个控制步都用模型规划。因此分类时应标清组件位于训练链还是在线执行链，不能只列模块名字。
- 该文自称首篇同时综述广义 VLA 与大参数 LVLA 的工作（arXiv v1 于 2024-05 首发并持续修订至 2026-05 v8），适合作为进入 VLA 文献地图时的**第一份总目录**。
- 在 HMI 六条技术路线中属于 **世界模型、VLA与Agent**，补齐「总索引有条目、本库无下钻页」的缺口。
- 与相邻方法对照时，优先看问题设定与接口，而不是只记算法名。

## 核心信息

| 字段 | 内容 |
|------|------|
| 英文标题 | A Survey on Vision-Language-Action Models for Embodied AI |
| 作者 | Yueen Ma、Zixing Song、Yuzheng Zhuang、Jianye Hao、Irwin King（通讯） |
| 机构 | 香港中文大学（CUHK）、布里斯托大学（University of Bristol，v8 PDF 中 Zixing Song 单位）、华为诺亚方舟实验室（Huawei Noah's Ark Lab） |
| 发表与 DOI | *IEEE TNNLS*, vol. 37, no. 7, pp. 3031–3051, Jul. 2026 · [10.1109/TNNLS.2025.3650584](https://doi.org/10.1109/TNNLS.2025.3650584) |
| 版本时间线 | v1（2024-05-23）→ v8（2026-05-01），54 页，786 篇参考文献，表 I–VIII，附录 A–E |
| 分类与 HMI | cs.RO（主）、cs.CL、cs.CV · HMI **P071**（世界模型、VLA与Agent） |
| 开源状态 | 综述；配套 [Awesome-VLA](https://github.com/yueen-ma/Awesome-VLA) 仅含文献索引与元数据 JSON（`README.md` 标 `CC BY 4.0` 徽标，根目录无独立 `LICENSE` 文件），无可执行策略/评测代码 |
| 原文入口 | [arXiv:2405.14093v8](https://arxiv.org/abs/2405.14093v8)（PDF）· [DOI](https://doi.org/10.1109/TNNLS.2025.3650584) |

## 核心原理

只要系统同时出现视觉、语言和机器人，就容易被统称为 VLA。这篇综述把研究形式化为语言条件机器人策略 $\pi(a_t \mid p, s_{\le t}, a_{<t})$ 与高层任务规划器 $\pi_\phi(\ell) \to \hat{p} = [p_1, \dots, p_N]$，并按三条主线组织（Fig. 3）：支撑 VLA 的**组件**（§III-A）、直接预测低层动作的 **control policy**（§III-B），以及把长指令拆成子任务的 **task planner**（§IV）。一个系统可以同时包含后两者，但评估指标、数据和实时性要求完全不同。

### 三条研究线与执行关系（对应 v8 Fig. 3）

```mermaid
flowchart LR
    R["VLA 研究分类（§III–§V）"] --> C["组件（§III-A）<br/>RL / PVR / 视频 / 动力学<br/>世界模型 / 推理 / Policy Steering"]
    R --> L["低层策略（§III-B）<br/>非 Transformer / Transformer / 多模态<br/>3D / 扩散 / 规划 / 点位 / LVLA"]
    R --> H["高层规划（§IV）<br/>整体式：E2E / 3D / Grounded<br/>模块式：语言 / 代码接口"]
    R --> D["资源与评测（§V）<br/>真机 / 仿真 / 自动采集<br/>人类数据 / 规划 / EQA"]
    H -->|层级系统中下发子任务条件| L
    C -->|训练或在线支持| L
    C -->|训练或在线支持| H
    D -.->|训练与评测| L
    D -.->|训练与评测| H
```

- **§III-A 组件**：按 RL、PVR（表 I）、视频表征、动力学学习（前向/逆向，表 II）、世界模型（LLM 诱导 / 视觉）、推理、Policy Steering 拆解；重点区分组件在**训练期**提供监督/表征，还是在**推理期**在线运行。
- **§III-B 低层控制策略（表 III）**：覆盖非 Transformer、Transformer、多模态指令、3D 视觉、扩散、3D+扩散、运动规划、点位动作与 LVLA；并专节比较 FiLM / cross-attention / concat / token 量化融合、RT 演化谱系、LVLA 与广义 VLA 的算力/速度权衡，以及机器人 Scaling Laws。
- **§IV 高层任务规划器（表 IV）**：分为整体式（Monolithic：End-to-End、3D Vision、Grounded）与模块式（Modular：语言接口、代码接口），分析二者在可训练成本、可执行保证与 API 封装负担之间的取舍。

## 工程实践

低层 VLA 可用非 Transformer、自回归 Transformer 或扩散/flow matching 生成动作，也可接入 3D 感知、点位动作或独立 action expert。真正需要对齐的是：输出是末端、关节还是技能 token；是单步还是 action chunk；闭环更新频率和端到端延迟是多少；低层控制器承担了哪些跟踪与安全功能；评测时是否换物体、场景、任务和本体。不指明动作接口的“成功率更高”无法说明身体控制层的优势。

| 检查项 | 结论 / 建议 |
|--------|------|
| 一手来源 | 回 arXiv v8 / TNNLS DOI / 官方仓核对数值与机构（注：Awesome-VLA README 仍把 Zixing Song 标为 CUHK，而 v8 PDF 首页为布里斯托大学） |
| 开源边界 | **文献索引仓库**：`yueen-ma/Awesome-VLA` 顶层仅含 `README.md`、`how-to-PR.md`、`imgs/` 及 `data/{institute_abbr,vla_models}.json`（2026-12-24 核查，712 stars，无 `LICENSE` 文件、API `license: null`） |
| 可复现性 | 本综述无统一代码、权重或自建评测脚本；具体模型的开源状态须回到各自实体页核实 |
| 本库定位 | 详情编译页；深入公式与全量对照表（表 I–VIII、附录 A–E）读原文 PDF |

## 源码运行时序图

**不适用。** [作者项目仓 Awesome-VLA](https://github.com/yueen-ma/Awesome-VLA) 仅维护论文列表与元数据 JSON（`data/vla_models.json`、`data/institute_abbr.json`），不含可运行的策略训练、推理或基准执行器。

## 实验与评测读法

- 论文包含 8 张主表/附录表：**表 I**（PVR）、**表 II**（动力学学习）、**表 III**（低层控制策略）、**表 IV**（高层任务规划器）、**表 V**（具身数据集，标明仿真来源与 RT-X 式 verb-skill 口径）、**表 VI**（仿真器与仿真基准，含场景/物体/物理引擎/观测/接触力）、**表 VII**（8 个 EQA 基准）与附录 **表 VIII**（VLM 骨干对照）。
- §V 分开归类真机数据与基准、仿真数据与评测、自动采集、人类数据、任务规划基准与 EQA；**不能**把数据规模或对话正确率直接读成机器人任务成功率。
- **表 VII 口径警示**：`EQA`、`IQUAD`、`MT-EQA`、`MP3D-EQA` 要求主动探索（`Explore: ✓`）并用 `Accuracy` 计分；`EgoVQA`、`EgoTaskQA`、`EQA-MX` 无主动探索（`Explore: ✗`）仍用 `Accuracy`；`OpenEQA` 无主动探索且改用开放答案 + `LLM Score`。探索前提、反馈来源与评分函数均不统一，数字不可直接横比。
- 综述**未统一重跑**所引模型，仿真回合也需与真机跟踪精度、控制周期和异常恢复分开核对。

## 结论

**先拆清论文报告的是支撑组件、低层动作策略，还是高层可验证子任务，再读对应数据与评测口径；「同属 VLA」不足以推出输出接口、算力预算或成功率可比。**

1. **分类先分训练链与执行链** — 视觉表征、动力学与世界模型有的只在训练期提供信号，有的每步在线调用，直接决定部署延迟与失败面。
2. **动作接口决定跨表可比性** — 多数低层策略输出末端位姿以换取跨本体泛化，代价是对精细灵巧操作受限；比较模型须写清末端/关节/点位/技能与闭环频率。
3. **整体式与模块式规划各有利弊** — 整体式可端到端微调但训练成本高且与 LVLA 功能重叠；模块式免训练但并非即插即用（语言规划易出不可执行子任务，代码规划依赖手工 API 封装）。
4. **评测指标不可混算** — §V 明确区分真机、仿真、规划与 EQA 基准；尤其是表 VII 混杂主动探索与非探索、固定准确率与 LLM 评分，禁止横向排名。
5. **从综述到复现须跳回一手仓库** — 配套 `Awesome-VLA` 是持续更新的 CC BY 4.0 徽标文献索引（无独立 LICENSE 文件、无运行代码），选型与复现必须核查单个模型实体页。

## 局限与风险

- **综述 §VI（a–i）指出的开放挑战**：① **安全优先**（需要现实常识、安全护栏、可解释性与不执行评测）；② **数据与基准**（需覆盖更广技能/物体/本体/环境，引入超越成功率的细粒度诊断指标）；③ **基础模型与泛化**（RFM 仍远未达到 NLP 中 LLM 的泛化水平）；④ **多模态融合**（音频、触觉、注视等有益但增加设计复杂度）；⑤ **长程框架**（层级框架增加复杂度与失败重规划延迟，亟需统一端到端框架）；⑥ **实时响应**（LVLA 的速度–容量权衡导致动态环境中动作过时）；⑦ **多智能体协同**；⑧ **伦理与社会影响**；⑨ **垂直应用**（医疗、无人机、四足、灵巧手与人形等）。
- **高层语义与物理可执行鸿沟**：语言模型给出语义上正确的步骤，不代表当前机器人能从所在状态完成它。可行的规划器必须读环境状态、技能前置/后置条件和失败反馈，并在技能执行后重新观测。对人形机器人，还需要明确的身体接口，把“拿起箱子”变成低层可跟踪、可中止、可恢复的条件。
- **元数据与策展差异**：勿把 HMI 解读中的工程判断写成作者承诺；另外注意 `Awesome-VLA` README 与 v8 PDF 在 Zixing Song 机构标注上存在差异（README 仍为 CUHK，v8 PDF 首页为布里斯托大学），arXiv `journal reference` 仍标 `Early Access` 而 Crossref 已给出正式卷期 `vol. 37, no. 7, pp. 3031–3051`。
- **时效性**：v8 参考文献截至于 2025 底/2026 初（如 XR-1、X-VLA），2026 下半年的 WAM、流式推理与 RL 后训练须配合更近的专题综述阅读。

## 与其他工作对比

| 维度 | 本工作（2405.14093v8） | [VLA 全生命周期综述](paper-vla-lifecycle-survey-2611-18372.md)（2611.18372） | [VLA 动作 Token 化综述](paper-vla-action-tokenization-survey.md)（2507.01925） | [VLA（方法页）](../methods/vla.md) | [VLA 开源复现全景](../overview/vla-open-source-repro-landscape-2025.md) |
|------|----------------------|---------------------------------------------------------------------------|--------------------------------------------------------------------------------|------------------------------------|-----------------------------------------------------------------------|
| 组织主轴 | 组件 / 低层控制策略 / 高层规划器三线 | 模型四轴 + 训练两轴 + 实时部署一轴 | 八类中间动作 token 家族 | 统一概念与方法总览 | 可复现实现、许可与工程门槛 |
| 回答的问题 | “哪些组件或范式属于 VLA，资源有哪些？” | “从数据到真机运行如何比较与选型？” | “VLA 中间输出什么，怎么接到底层？” | “VLA 机制、代表作与演进是什么？” | “今天能跑起来哪些开源仓库？” |
| 覆盖与时间 | 786 篇文献，v1 2024 → v8 2026（TNNLS） | 88 项工作 / 22 模型精比（2026-11） | 聚焦动作表示分类（2025-07） | 随本库持续更新 | 随开源生态盘点更新 |
| 关系/取舍 | 最适合做总目录与分类入口 | 更偏工程选型、扰动基准与时延对齐 | 更聚焦动作接口设计 | 综述抽象对象的站内主干页 | 综述的复现落地补充 |

## 关联页面

- [VLA 纵深路线（Stage 0）](../../roadmap/depth-vla.md)
- [VLA 全生命周期综述（2611.18372）](paper-vla-lifecycle-survey-2611-18372.md)
- [VLA 动作 Token 化综述（2507.01925）](paper-vla-action-tokenization-survey.md)
- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [vla](../methods/vla.md)
- [vla-open-source-repro-landscape-2025](../overview/vla-open-source-repro-landscape-2025.md)
- [openvla](paper-openvla.md)
- [π0-policy](../methods/pi0-policy.md)

## 参考来源

- [v8 原文核对与版本说明](../../sources/papers/ma-vla-survey-arxiv-2405-14093v8.md)
- [sources/papers/hmi_p071_vla-survey-embodied.md](../../sources/papers/hmi_p071_vla-survey-embodied.md)
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)

## 推荐继续阅读

- [arXiv:2405.14093v8（PDF 全文）](https://arxiv.org/pdf/2405.14093v8)
- [IEEE TNNLS 正式发表页（DOI: 10.1109/TNNLS.2025.3650584）](https://doi.org/10.1109/TNNLS.2025.3650584)
- [作者维护配套仓库 Awesome-VLA](https://github.com/yueen-ma/Awesome-VLA)
- [HMI 逐篇解读 P071](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P071.md)
