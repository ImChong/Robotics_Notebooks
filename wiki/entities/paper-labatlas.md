---
type: entity
project_id: labatlas
arxiv: "2612.35038"
project: https://csu-jpg.github.io/LabAtlas.github.io/
code: https://github.com/CSU-JPG/LabAtlas
repository_owner: CSU-JPG
dataset: https://huggingface.co/datasets/CSU-JPG/LabAtlas
tags: [paper, benchmark, robot-use-agent, scientific-experimentation, code-as-policy, manipulation, isaac-sim]
status: complete
updated: 2026-12-28
original: ../../sources/papers/labatlas_arxiv_2612_35038.md
sources:
  - ../../sources/papers/labatlas_arxiv_2612_35038.md
  - ../../sources/repos/labatlas.md
  - ../../sources/sites/labatlas.md
  - ../../sources/datasets/labatlas.md
related:
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
  - ../methods/robot-policy-learning.md
  - ../methods/ai-benchmark-evaluation.md
  - ./paper-codeactionbench.md
  - ./paper-embodiedswe.md
summary: "45个科学实验的物理仿真基准，用353个独立评分条件分离机器人操作、样本处理与科学观测证据；最强编码智能体只完整完成26/45。"
---

# LabAtlas：具身智能自主科学实验评测

## 一句话定义

给通用编码智能体一份实验规程，而不是控制脚本；让其通过 RGB-D 观测、运动学与关节控制操纵仿真仪器，再由独立验证器评估操作是否完成、产生了什么有效实验观测。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CSR | Complete Success Rate | 满足全部评分条件的实验比例 |
| GCR | Global Completion Rate | 所有评分条件整体通过比例 |
| MCR | Mean Completion Rate | 各实验内部通过比例的平均 |
| RGB-D | RGB and Depth | 彩色及深度图像 |
| USD | Universal Scene Description | 仿真场景与资产描述 |
| FK / IK | Forward / Inverse Kinematics | 正 / 逆运动学 |

## 为什么重要

完成动作与获得有效数据不是一回事。机器人即便完成了物体搬运、仪器操作和样本处理，也可能漏掉对照组测量、连续稳态窗口或有效时间戳。LabAtlas 把这些证据加入评分，而非仅检测目标物体到达位置。

## 核心机制与流程总览

每个实验 E=(S0,Π,C)：固定初始场景 S0、公开规程与交互接口 Π、独立评估条件集合 C。45 个实验、八学科、十种机器人平台，353 个评分条件（每任务4–17个）。覆盖物理仪器18项、湿实验21项、仪器分析6项。按科学目标另分对照实验、定律验证、现象观察、定量测量和样本制备。依据设备照片、技术文件与教材建立可操作 USD 资产；PhysX 处理刚体、关节及接触，专门过程模型处理仪器响应、物料守恒、溶解等现象，不能视作完整现实化学模拟。

```mermaid
flowchart TD
  A["实验规程和仪器参考"] --> B["USD 功能资产与固定工作站"]
  B --> C["规划-执行-验证构造专家轨迹"]
  C --> D["冻结初态和任务包"]
  D --> E["Harbor agent 容器"]
  D --> F["Isaac Sim 服务"]
  E -->|"RobotClient 动作与观测请求"| F
  F -->|"RGB-D、本体状态及声明读数"| E
  F --> G["可信最终 episode 证据"]
  G --> H["独立 verifier"]
  H --> I["逐条件通过及 CSR / GCR / MCR"]
```

若实验 i 有 Ki 项判据、满足 ki：CSR=mean(ki=Ki)，GCR=Σki/ΣKi，MCR=mean(ki/Ki)。前者要求全部通过，后两者分别按条件、按任务等权。事件、状态与持续时间条件可分别评分；持续窗口失效会重新计时。评估检测物理证据是否产生，不单独保证 agent 正确理解或解释结果。

## 源码运行时序图

固定仓库提交 18bf059d4edd5a1cf1ab28050ed727d0aee459bd 中，Harbor 入口、RobotClient、server/Trial、任务工作站与独立 verifier 构成实际调用链：

```mermaid
sequenceDiagram
  participant H as Harbor
  participant A as Agent
  participant R as RobotClient
  participant S as RobotServer / Trial
  participant P as Isaac workcell
  participant V as Private verifier
  H->>S: Load frozen scene and seed
  H->>A: Public instruction and budget
  A->>R: spec / observe / fk or ik
  R->>S: Bounded RPC
  S-->>R: Measured state and camera data
  R-->>A: Observation
  loop Act and inspect
    A->>R: submit or timed observe
    R->>S: Request with step and image bounds
    S->>P: Advance physical steps
    P-->>S: State and physical evidence
    S-->>R: Execution status and observations
    R-->>A: Revise program
  end
  H->>V: Collect trusted final episode
  V-->>H: Independent reward and scoring evidence
```

默认思考时仿真暂停，只有动作与定时采样推进物理时钟。Agent 的状态不包含 verifier 隐藏规则和全局真值；查询 FK/IK 只是几何可行性接口，不保证物理操作成功。

## 工程实践

- 标准预算：2小时计费时间、1500固定视角图像（RGB与深度分别计数）、100自由视角、最多2次重置。各任务物理120/240/480 Hz、共600秒仿真上限，预算跨重置累计，但只评分最后一次 episode。纯渲染时间不计入墙钟，若与模型请求重叠则计入。论文有1个 Gemini 4 Carbon 恢复运行例外。
- 源码 Apache-2.0，Harbor 0.23.0，Docker 中 NVIDIA Isaac Sim 6.2；任务配置、仿真适配、Python SDK、verifier、Oracle 复放入口公开。独立下载 USD 场景与动作文件，再用 `scripts/prepare_assets.py` 安排至任务包；参考轨迹由作者确认可复放，不等于新 agent 复现。
- [公开数据](https://huggingface.co/datasets/CSU-JPG/LabAtlas) 提供45场景、45专家动作、135仪器等资产、50实验室和更新的405运行记录（9 agent）；论文 v1 的统计是8 agent ×45任务=360试验。数据卡更新与论文统计不可混算。
- 本地原仓库 GPU-free 单元测试 93 项中88通过、5跳过（缺 pinned Harbor）；这是模拟接口与测试替身验证，不是完整仿真或实机闭环。
- 项目网页的 privileged full-state 模式明确为后续计划；目前标准及 Oracle 界面不是 full-state 干预模式。第三方机器人资产与容器许可另行核对。

## 实验结果（作者报告）

论文表1：八种 agent 每任务单次，均 high reasoning effort，跨 harness 不是模型本身的公平因果对照。

| 模型 | CSR | GCR / MCR |
|---|---:|---:|
| GPT-6.3 Astra | 26/45 = 57.8% | 73.7% / 76.8% |
| GPT-6.2 Astra | 15/45 = 33.3% | 46.7% / 53.8% |
| GPT-6.2 Sol | 7/45 = 15.6% | 45.0% / 49.3% |
| Opus 5.5 | 7/45 = 15.6% | 30.6% / 35.0% |
| Gemini 4 Carbon | 6/45 = 13.3% | 23.2% / 26.8% |
| Gemini 4 Neon | 7/45 = 15.6% | 28.3% / 33.0% |
| Kimi 3.1 Pro | 0/45 | 7.6% / 7.8% |
| DeepSeek V4.1 Flash | 1/45 = 2.2% | 11.9% / 14.3% |

34个需要操作与观测的任务，共272次试验：81次所有物体操作/仪器控制通过，其中24次缺观测（29.6%）；再限定样本处理也完全通过的70次中，14次仍缺观测（20.0%）。19次仅差一项的任务有11次缺观测。八种 agent 的独立成功并集只有29/45，不是联合作业成绩。样本制备仅1/56成功；长任务（≥10条件）仅2/72成功。全部未成功的291次中236次未耗尽墙钟或步数；不能简单归因于超时。

## 与其他基准对比

[CodeActionBench](paper-codeactionbench.md) 用物理终态核验通用智能体的双臂操作。LabAtlas 还将样本处理和科学观测纳入逐条件评分。选择评测时，先确认任务完成是否还要求提供有效的观测证据。

## 局限与风险

- 所有统计来自固定初始状态和单次仿真试验；不估计多初态鲁棒性、随机方差或真实实验室能力。
- 科学问题已经给定，不是从提出假设、实验设计到研究发现自主闭环。物理过程的解析一致性检查不是与实物仪器独立标定。
- 判据通过表示可信模拟物理证据达到阈值，不等于 agent 正确分析。不同硬件组合的任务分布不一致，也不宜因果归因单、双臂差异。
- 运行时间、图像与 token 的描述性对比不能单独证明最佳推理预算。真实湿实验须另行验证安全、精度、传感器噪声与操作依赖。

## 结论

面向机器人实验和工程验收，除了任务成功率还要区分部分操作完成、产生有效证据和该证据是否支持目标结论：

1. 预先冻结可复现条件、规定时间窗口与完整证据集合。
2. 使独立验收与控制器自报成功分离。
3. 报告任务级成功、逐条件、及其失败原因；同分可能具有不同证据价值。
4. 将仿真一致性、实机标定和实际安全验证分开。

## 关联页面

- [机器人操作](../tasks/manipulation.md)
- [双臂操作](../tasks/bimanual-manipulation.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：在仿真任务层区分单项操作通过、完整任务成功与真机验收。
- [CodeActionBench](paper-codeactionbench.md)
- [EmbodiedSWE](paper-embodiedswe.md)

## 参考来源

- [论文全文核对](../../sources/papers/labatlas_arxiv_2612_35038.md)
- [官方代码归档](../../sources/repos/labatlas.md)
- [项目网站归档](../../sources/sites/labatlas.md)
- [公开数据归档](../../sources/datasets/labatlas.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2612.35038)
- [官方项目页及排行榜](https://csu-jpg.github.io/LabAtlas.github.io/)
- [仓库](https://github.com/CSU-JPG/LabAtlas)
- [数据集](https://huggingface.co/datasets/CSU-JPG/LabAtlas)
