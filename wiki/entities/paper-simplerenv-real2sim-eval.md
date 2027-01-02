---
type: entity
tags:
- paper
- vla
- evaluation
- sim2real
- manipulation
- benchmark
- google-deepmind
- berkeley
- stanford
- physical-ai
- awesome-physical-ai
- eval
status: complete
original: ../../sources/papers/simplerenv_arxiv_2405_05941.md
updated: 2027-01-02
arxiv: '2405.05941'
venue: arXiv 2024
code: https://github.com/simpler-env/SimplerEnv
related:
- ../methods/vla.md
- ../concepts/sim2real.md
- ../methods/robotics-transformer-rt-series.md
- ../overview/awesome-physical-ai-technology-map.md
- ./paper-simfoundry-real2sim-scene-generation.md
- ../queries/embodied-eval-benchmark-selection-loop.md
- ../entities/awesome-physical-ai-natnew.md
sources:
- ../../sources/papers/simplerenv_arxiv_2405_05941.md
- ../../sources/sites/simpler-env.md
- ../../sources/repos/simplerenv.md
- ../../sources/repos/pai_awesome_eval_116_simplerenv.md
- ../../sources/repos/awesome-physical-ai-union-catalog.md
- ../../sources/repos/awesome-physical-ai-natnew.md
- ../../sources/repos/awesome-physical-ai-aichr.md
summary: SIMPLER / SimplerEnv（arXiv:2405.05941）：real-to-sim 评测通才操作策略；对齐控制与视觉 gap 后 sim 与 Google Robot / Bridge WidowX 真机强相关；Apache-2.0 开源。
project_id: simplerenv-real2sim-eval
authors:
  - "Xuanlin Li"
  - "Kyle Hsu"
  - "Jiayuan Gu"
  - "Karl Pertsch"
  - "Oier Mees"
  - "Homer Rich Walke"
  - "Chuyuan Fu"
  - "Ishikaa Lunawat"
  - "Isabel Sieh"
  - "Sean Kirmani"
  - "Sergey Levine"
  - "Jiajun Wu"
  - "Chelsea Finn"
  - "Hao Su"
  - "Quan Vuong"
  - "Ted Xiao"
---

# SIMPLER：在仿真中评估真机操作策略 / Evaluating Real-World Robot Manipulation Policies in Simulation

**SIMPLER**（*Evaluating Real-World Robot Manipulation Policies in Simulation*，[arXiv:2405.05941](https://arxiv.org/abs/2405.05941)，[SimplerEnv](https://github.com/simpler-env/SimplerEnv)）提出 **real-to-sim evaluation**：在 purpose-built 仿真中跑 **已在真实数据上训练** 的通才策略，使分数与真机 ** scalable、可复现且强相关**——方向与常见的 sim-to-real **训练** 相反。

> 署名核对（2027-01-02）：[arXiv:2405.05941v1 作者元数据](https://arxiv.org/abs/2405.05941v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**不必建 digital twin：通过对齐控制与视觉（系统辨识、绿幕背景、纹理烘焙等），SIMPLER 环境让 RT-1-X、Octo 等在 Google Robot / Bridge WidowX 设定上的仿真成功率与真机表现强相关，并保留对分布偏移的敏感性。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SIMPLER | Simulated Manipulation Policy Evaluation for Real Robot Setups | 论文套件名 |
| VLA | Vision-Language-Action | 常见被评测通才策略族 |
| RT-1 | Robotics Transformer 1 | Google 通才操作策略系列 |
| Bridge | BridgeData V2 | WidowX 等常用真机数据/评测设定 |
| Real-to-sim | Real-world data → Simulation eval | 本文评测方向（非 sim2real 训练） |

| PAI | Physical AI | 具身/物理智能策展主题 |
| RL | Reinforcement Learning | 评测统计口径常用于 RL |

## 为什么重要

- **VLA 时代评测瓶颈：** 策略越 generalist，真机 sweep 任务/场景的成本越高；SIMPLER 给出 **可开源复现** 的代理指标。
- **相关性 > 像素保真：** 证明「略简化的 sim」仍可做 **ranking / behavior mode** 分析（含 OOD 敏感性）。
- **工程入口统一：** Gym API + 一行 import + 官方 RT-1/Octo 推理脚本，降低 lab 间对比摩擦。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | UCSD、Stanford、UC Berkeley、Google DeepMind 等 |
| **套件** | Google Robot（RT 系）+ Bridge V2 / WidowX 等 |
| **实证** | 多开源策略 paired eval，~1500 episodes，sim–real **强相关** |
| **开源** | **已开源** — [simpler-env/SimplerEnv](https://github.com/simpler-env/SimplerEnv) |

## 核心原理

```mermaid
flowchart TB
  pol["真实数据训练的 policy<br/>RT-1-X / Octo / …"]
  align["gap 缓解<br/>控制辨识 · 绿幕 · 纹理烘焙"]
  sim["SIMPLER Gym 环境"]
  met["成功率 / 行为模式"]
  real["配对真机评测"]
  pol --> align --> sim --> met
  real -.->|"Pearson 强相关"| met
```

关键设计选择：**不** 追求全场景 digital twin，而优化 **policy 排名与行为诊断** 与真机一致。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant User as 评测脚本
  participant Env as SIMPLER Gym 环境
  participant Pol as 预训练 policy 推理
  participant Log as 指标聚合
  User->>Env: reset(task, embodiment)
  loop episode
    Env->>Pol: 观测（可对齐视觉）
    Pol->>Env: 动作
    Env->>Env: 物理步进
  end
  Env->>Log: success / 行为统计
  Note over User,Log: 仓库 README + example.ipynb 为入口
```

## 工程实践

| 项 | 建议 |
|----|------|
| **安装** | 克隆 [SimplerEnv](https://github.com/simpler-env/SimplerEnv)，按 README 装依赖与资产 |
| **基线** | 先用官方 RT-1 / Octo 脚本对齐 published 相关曲线，再评自研 VLA |
| **解读** | sim 升 ≠ 真机必升；关注 **相对排序** 与 **shift 敏感性** 是否与真机一致 |
| **扩展** | 文档含 **新建环境** workflow——新机器人/setup 应对齐控制/视觉 gap 方法 |

## 实验与评测

- **评测对象：** 在真实数据上训练的通才操作策略（RT-1 / RT-1-X、Octo 等），用官方推理脚本在 SIMPLER 环境中运行。
- **设定：** Google Robot（RT 系评测设定）与 Bridge V2 / WidowX；gap 缓解手段为离线系统辨识、绿幕观测（真机背景贴图）、物体纹理烘焙。
- **实证：** 多个开源策略做 **paired sim-and-real** 评测，约 **1500 episodes**，报告 sim 与真机成功率 **强 Pearson 相关**；sim 同时反映 **分布偏移敏感性** 等行为模式。
- **读法：** 相关性针对 **策略排序 / 行为诊断**，不承诺绝对成功率可迁移；本库未搬运逐任务数字，以原文表格为准。

### 图 6 与表 IV：看相对排序，也看绝对分数偏差

Google Robot 的四张图覆盖易拉罐拾取、移近、抽屉开合与放入抽屉。Visual Matching 的分任务 Pearson r 有 0.855 至 0.983 的差别；例如放入抽屉为 r=0.969、MMRV=0.000，而 Variant Aggregation 同列为 r=0.235、MMRV=0.148。并非视觉匹配在每一列都更高：移近任务 r 为 0.855 对 0.887，MMRV 均为 0.111。六个策略组中，抽屉开合的 RT‑1（收敛）真机均值 0.870、Visual Matching 0.730，说明排序近并不意味着绝对成功率可以代用。表 IV 不包括 WidowX，后者请另查图 7/表 V。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [SimFoundry](./paper-simfoundry-real2sim-scene-generation.md) | SimFoundry 从单段真机视频**重建 sim-ready 数字孪生**并生成 digital cousins，同时服务 real-to-sim 评测与 sim-to-real 训练；SIMPLER **不追求 digital twin**，只对齐控制/视觉 gap 以保排名相关 |
| [RoboDojo](./robodojo.md) | RoboDojo 用 Isaac 仿真 42 任务 + RealEval 云真机在**同一接口**直接报告 sim 与真机；SIMPLER 以仿真为真机的**代理**，靠 paired eval 验证相关性 |
| [LIBERO](./libero-benchmark.md) | LIBERO 是固定仿真任务套件，考察终身学习/迁移中的分布偏移；SIMPLER 评的是**已在真实数据上训练**的策略，核心诉求是 sim 分数能预测真机 |
| [sim↔real 评测 gap](../concepts/sim-vs-real-eval-gap.md) | 该概念页的「real-to-sim 相关性锚定」路线（报告排名相关而非绝对分），SIMPLER 是这一路线的代表性工程实现 |

## 结论

**SIMPLER 的价值是「可扩展、可复现的 VLA 评测代理」，不是替代每一次真机 gold-standard。**

1. 优先用于 **多 checkpoint / 多任务 sweep** 与 **行为模式** 诊断。
2. 环境构建投资应花在 **相关性对齐**，而非 art-heavy digital twin。
3. 与 [Sim2Real](../concepts/sim2real.md) 训练链正交：本文是 **eval 反向** 用 sim。
4. 开源栈可直接接入 [VLA](../methods/vla.md) 方法页的 benchmark 叙事。

## 局限与风险

- 覆盖 **特定 embodiment/setup**（Google Robot、Bridge 等）；新人形/新相机需重建对齐流程。
- 相关性强 ≠ **绝对成功率** 可迁移；部署前仍需目标真机抽检。
- 依赖外部 **policy checkpoint** 与推理栈版本。

## 项目资源与工程补充

### 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 116/384 |
| 分组 | Evaluation Methodology |
| 来源清单 | natnew |
| 主链接 | <https://simpler-env.github.io/> |

### 核心原理

Aligned simulator-based evaluation that correlates with real-robot performance for VLAs.

该条目在 Physical AI 清单中的角色是 **eval**，分组 **Evaluation Methodology**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

### 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://simpler-env.github.io/> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |
| 源码运行时序图 | 见本页同名小节；此处旧清单不是独立的软件项目。 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

### 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [VLA](../methods/vla.md) · [RT 系列](../methods/robotics-transformer-rt-series.md)
- [Sim2Real](../concepts/sim2real.md)
- [SimFoundry](./paper-simfoundry-real2sim-scene-generation.md) — 另一条 real2sim 场景生成线
- [Query：具身大模型评测基准选型](../queries/embodied-eval-benchmark-selection-loop.md) — 属第 ④ 层「sim↔real 评测 gap 校准」：以 paired sim-and-real 的排名相关性验证仿真评测能否外推真机

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

## 参考来源

- [SimplerEnv arXiv 归档](../../sources/papers/simplerenv_arxiv_2405_05941.md)
- [simpler-env 项目页归档](../../sources/sites/simpler-env.md)
- [SimplerEnv 仓库归档](../../sources/repos/simplerenv.md)

- [`sources/repos/pai_awesome_eval_116_simplerenv.md`](../../sources/repos/pai_awesome_eval_116_simplerenv.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://simpler-env.github.io/>

## 推荐继续阅读

- [arXiv:2405.05941](https://arxiv.org/abs/2405.05941)
- [项目页](https://simpler-env.github.io/)
- [GitHub: simpler-env/SimplerEnv](https://github.com/simpler-env/SimplerEnv)

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
