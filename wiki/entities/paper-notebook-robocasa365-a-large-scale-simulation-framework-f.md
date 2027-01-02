---
type: entity
tags: [paper, humanoid-paper-notebooks, simulation, benchmark]
status: complete
updated: 2027-01-02
arxiv: "2603.04356"
summary: "RoboCasa365 是一个面向通才机器人训练与评测的大规模仿真框架，在已有 RoboCasa 基础上大幅扩展资产、环境、任务与数据集。它包含 365 个日常任务、2500 个多样厨房场景、600+ 小时人类演示与额外 1600 小时合成演示，并提供系统化基准用于训练与评测通才机器人模型。框架支持多种形态的移动操作机器人——单臂移动平台、人形机器人、带臂四足——并面向多任务学习、机器人基础模型训练、终身学习等不同问题设定提供系统化评测。"
original: ../../sources/papers/humanoid_pnb_robocasa365.md
sources:
  - ../../sources/papers/humanoid_pnb_robocasa365.md
related:
  - ../overview/paper-notebook-category-11-simulation-benchmark.md
  - ../overview/humanoid-paper-notebooks-index.md
authors:
  - "Soroush Nasiriany"
  - "Sepehr Nasiriany"
  - "Abhiram Maddukuri"
  - "Yuke Zhu"
institutions: [ut-austin, nvidia]
---

# RoboCasa365

**RoboCasa365: A Large-Scale Simulation Framework for Training and Benchmarking Generalist Robots** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：11_Simulation_Benchmark），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

> 署名核对（2027-01-02）：[arXiv:2603.04356v1 作者元数据](https://arxiv.org/abs/2603.04356v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2603.04356v1) 中明确匹配的已注册机构：University of Texas at Austin、NVIDIA。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

RoboCasa365 是一个面向通才机器人训练与评测的大规模仿真框架，在已有 RoboCasa 基础上大幅扩展资产、环境、任务与数据集。它包含 365 个日常任务、2500 个多样厨房场景、600+ 小时人类演示与额外 1600 小时合成演示，并提供系统化基准用于训练与评测通才机器人模型。框架支持多种形态的移动操作机器人——单臂移动平台、人形机器人、带臂四足——并面向多任务学习、机器人基础模型训练、终身学习等不同问题设定提供系统化评测。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| Generalist Robot | 通才机器人，一模型多任务多形态 |
| 365 Tasks | 365 个日常任务 |
| Multi-task Learning | 多任务学习 |
| Foundation Model | 机器人基础模型 |
| Lifelong Learning | 终身学习 |
| Mobile Manipulator | 移动操作机器人（含人形/四足） |

## 为什么重要

- **规模 + 多形态**是训练机器人基础模型的底座，人形是其中一等公民；
- **大量合成演示**缓解真实数据稀缺；
- **终身学习/基础模型设定**指向通用机器人智能的评测方向；
- 与本仓 11 其它基准（RoboCasa、ManiSkill-HAB、BiGym）一脉相承、规模更大。

## 流程总览

```mermaid
flowchart TD
    BASE["起点：RoboCasa 仿真框架"] --> AS["3.1 资产扩展<br/>新增 57 类 3D 物体；可交互 fixtures / 电器扩到 456 个实例、12 类"]
    BASE --> SC["3.2 厨房场景<br/>目标场景 10 个（10 layout × 10 style 配对）<br/>预训练场景 50 layout（Zillow 真实房源数字表亲）× 50 style = 2500"]
    AS --> TK
    SC --> TK
    subgraph TK["3.3 365 个日常任务"]
        AT["65 个原子任务（含新增 40 个）"]
        LLM["LLM 生成 60 个 activity<br/>→ 每个 activity 的 task blueprint → 人工写任务代码"] --> CT["300 个复合任务（83 沿用 + 217 新增）"]
    end
    TK --> DS
    subgraph DS["3.4 数据集"]
        PH["预训练人类演示：300 任务 × 100 条遥操作（预训练场景）"]
        MG["MimicGen：60 个原子任务，以 100 条演示为种子各生成 10k 条"]
        TG["目标数据：50 个任务 × 500 条人类演示（目标场景）"]
    end
    DS --> BM["第 4 节 基准评测<br/>多任务训练 / 基础模型预训练 + 微调 / 终身学习 / 预训练数据组成研究"]
```

图依据：论文 §3（3.1 资产、3.2 场景、3.3 任务、3.4 数据集，Fig. 2 / Fig. 3）与 §4 实验划分

## 核心机制

1. **大规模扩展 RoboCasa**：365 任务、2500 场景、600h+1600h 演示；
2. **多形态支持**：单臂/人形/带臂四足；
3. **系统化基准**：面向多任务、基础模型、终身学习；
4. **通才机器人训练/评测平台**。

方法拆解（深读笔记小节）：在 RoboCasa 上大规模扩展；多形态支持；系统化基准与问题设定；🧭 整体流程（mermaid）。

## 工程实践

- 可围绕三类标准化评测协议使用 RoboCasa365：300 个预训练任务的 100 条/任务遥操作数据 + MimicGen 10k 合成演示用于基础模型预训练，50 个目标任务 × 500 条演示用于微调与终身学习评估，并在单臂移动平台、人形及带臂四足多形态上统一评测。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

训练**通才机器人**缺**足够大、足够系统**的仿真与基准： - 任务/场景/数据规模不足； - 缺**跨形态**（含人形）统一平台； - 缺面向**基础模型/终身学习**的系统化评测设定。

RoboCasa365 要：一个**大规模、多形态、系统化**的训练与评测框架。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 11_Simulation_Benchmark |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/RoboCasa365__A_Large-Scale_Simulation_Framework_for_Training_and_Benchmarking_Generalist_Robots/RoboCasa365__A_Large-Scale_Simulation_Framework_for_Training_and_Benchmarking_Generalist_Robots.html> |
| arXiv | <https://arxiv.org/abs/2603.04356> |
| 发表 | 2026 年 3 月 |
| 会议 | ICLR（会议贡献，见原文） |
| 项目主页 | [robocasa.ai](https://robocasa.ai/) |
| 笔记阅读日期 | 2026-06-21 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**RoboCasa365 的贡献不是新算法而是新底座：把 RoboCasa 扩到 365 任务 / 2500 场景 / 600h+ 人类演示 + 1600h 合成演示，并把「跨形态」与「基础模型、终身学习」直接写进评测设定。**

- 真正起作用的是规模与设定的组合：任务与场景数决定覆盖面，1600 小时合成演示决定能否绕开真实数据稀缺，多任务 / 基础模型 / 终身学习三种问题设定决定这批数据能被怎么用。
- 多形态支持（单臂移动平台、人形、带臂四足）是这一版的分水岭：人形在其中是一等公民，而非附带兼容。
- 适用边界写在数据本身：场景主体是**厨房**与日常任务，结论能否外推到非家居场景，本页没有作出承诺。
- 与本仓 11_Simulation_Benchmark 下的 RoboCasa、ManiSkill-HAB、BiGym 一脉相承，差别在规模与跨形态覆盖，而不在评测哲学。
- 本页为深读笔记编译的笔记摘要；具体基线成绩与消融以笔记页和论文 PDF 为准。

## 与其他工作对比

- 与 [paper-notebook-category-11-simulation-benchmark](../overview/paper-notebook-category-11-simulation-benchmark.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限与风险

- 资产与 2,500 个场景以家居厨房日常操作为核心，结论不能直接外推至户外、工厂或重接触工业装配环境；具体各基线分项指标需核对论文正文实验表。

## 关联页面

- 分类父节点：[paper-notebook-category-11-simulation-benchmark](../overview/paper-notebook-category-11-simulation-benchmark.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)：了解移动与操作协同。
- [遥操作](../tasks/teleoperation.md)：了解操作员与机器人之间的接口。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照仿真评测基准选型与闭环验证路径。

## 参考来源

- [humanoid_pnb_robocasa365.md](../../sources/papers/humanoid_pnb_robocasa365.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/RoboCasa365__A_Large-Scale_Simulation_Framework_for_Training_and_Benchmarking_Generalist_Robots/RoboCasa365__A_Large-Scale_Simulation_Framework_for_Training_and_Benchmarking_Generalist_Robots.html>
- 论文：<https://arxiv.org/abs/2603.04356>
- [arXiv PDF](https://arxiv.org/pdf/2603.04356)：已核对 `arXiv:2603.04356v1` PDF（摘要、§1 引言、§3 资产/场景/任务/数据框架及 §4 多任务/基础模型/终身学习评测设定）。

## 推荐继续阅读

- [机器人论文阅读笔记：RoboCasa365](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/RoboCasa365__A_Large-Scale_Simulation_Framework_for_Training_and_Benchmarking_Generalist_Robots/RoboCasa365__A_Large-Scale_Simulation_Framework_for_Training_and_Benchmarking_Generalist_Robots.html)
