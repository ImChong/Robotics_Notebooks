---
type: entity
project_id: maniladder-2611-16374
tags: [paper, benchmark, manipulation, evaluation, difficulty, sim2real, nus, ntu, nju, sjtu, pku, hkust]
status: complete
updated: 2027-01-02
arxiv: "2611.16374"
project: https://maniladder-benchmark.github.io/
code: https://github.com/HeegerGao/ManiLadder-Benchmark
original:
  - ../../sources/papers/maniladder-arxiv-2611-16374.md
sources:
  - ../../sources/papers/maniladder-arxiv-2611-16374.md
  - ../../sources/sites/maniladder-project.md
  - ../../sources/repos/maniladder-benchmark.md
related:
  - ./paper-manipulation-benchmark-audit.md
  - ./libero-benchmark.md
  - ./paper-justrua-robot-use-agents.md
summary: "ManiLadder 用参考策略与一致训练预算校准 112 个操作任务的四级难度，提出按等级和覆盖率判断能力的 AL@50；官方实现、数据与基线模型已公开。"
authors:
  - "Chongkai Gao"
  - "Jieao Shi"
  - "Zhaoyu Mu"
  - "Yudi Lin"
  - "Xuanwei Liu"
  - "Wei Ken Ng"
  - "Baiye Cheng"
  - "Anqi Chen"
  - "Kerun Liu"
  - "Zhuoran Li"
  - "Xuchuan Huang"
  - "Haoyang Li"
  - "Shengjia Zhu"
  - "Nga Teng Chan"
  - "Yuxuan Zhang"
  - "Xingyu Chen"
  - "Lin Shao"
---

# ManiLadder: Benchmarking Robot Manipulation Through a Categorized and Multi-Difficulty Level Task Ladder｜ManiLadder：操作难度阶梯基准

> 署名核对（2027-01-02）：[arXiv:2611.16374v1 作者元数据](https://arxiv.org/abs/2611.16374v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**ManiLadder** 将机器人操作评测分解为任务类别与四级难度，以统一参考策略和训练预算校准任务难度，比单一平均成功率更清楚地定位策略短板。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AL@50 | Attained Level at 50% | 同时要求等级、任务覆盖率和成功率 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| IL | Imitation Learning | 模仿学习 |
| Sim2Real | Simulation to Reality | 从仿真到真实系统的迁移 |

## 为什么重要

平均成功率相近的操作策略，可能分别卡在柔性物体、双臂、长程任务或基础接触控制。分类型分难度报告能揭示不同能力短板，避免用单一排行榜分数掩盖失败模式。

## 核心信息

| 项 | 内容 |
|---|---|
| 原文 | [arXiv:2611.16374v1](https://arxiv.org/abs/2611.16374) |
| 项目 | [ManiLadder](https://maniladder-benchmark.github.io/)（已核对项目页，开放数据集与模型入口） |
| 范围 | **112 项**操作任务，**4 级**难度 |
| 真机 | **8 项**对应任务，每项 **50 次** |
| 官方资源 | [MIT 源码](https://github.com/HeegerGao/ManiLadder-Benchmark) · [原始数据](https://huggingface.co/datasets/Linslab/ManiLadder_Dataset) · [基线模型](https://huggingface.co/Linslab/ManiLadder_Models) |
| 机构 | 新加坡国立大学、南洋理工大学、多伦多大学、华中科技大学、南京大学、瑞典皇家理工学院、上海交通大学、北京大学、香港科技大学 |

## 核心原理

1. 在不同操作任务类型及机器人形态下组织基准，采用同一参考策略和受控数据/训练预算校准任务难度。
2. 每任务 20 条示范、40k 训练步，每 5k 步以 50 回合评测。用小型流匹配参考策略的峰值成功率分 L1–L4（60%–100%、24%–58%、6%–22%、0%–4%），不合区间则修改任务再标定。**难度依赖参考策略和预算**。
3. 评测新策略时按任务类别、难度级别统计成功率与覆盖率。AL@50 定义：只有目标级和所有更低级的每一级中，至少 **80%** 的任务成功率达到 **50%**，才算达成目标等级。

### 流程总览

```mermaid
flowchart TD
  A["候选操作任务"] --> B["任务类型与本体分类"]
  B --> C["相同示教量和训练预算"]
  C --> D["统一参考策略训练评测"]
  D --> E["按结果校准四级难度"]
  E --> F["112 项分级任务集"]
  F --> G["对待测策略做相同协议评测"]
  G --> H["各类别各等级成功率"]
  H --> I["AL@50 及失败模式"]
  F --> J["选择 8 个对应真机任务对照"]
```

## 源码运行时序图

按 [官方源码归档](../../sources/repos/maniladder-benchmark.md) 核对公开脚本；图示为静态核验，不是运行日志。

```mermaid
sequenceDiagram
  actor U as 使用者
  participant S as scripts/run_pipeline.sh
  participant D as generate_demos.py
  participant P as preprocess_for_il 与 extract_radio_features
  participant T as flow_matching.train
  participant E as flow_matching.evaluate
  participant G as Gymnasium 与 Genesis
  U->>S: 指定任务 ID、示范量和评测回合数
  S->>D: 采集专家示范
  D->>G: 注册任务并执行专家动作
  D-->>P: 轨迹 H5
  S->>P: 预处理并提取 RADIO 特征
  P-->>T: 规范化数据及统计
  S->>T: 训练流匹配策略
  T-->>S: 最终检查点
  S->>E: 传入检查点和评测配置
  loop 每回合
    E->>G: reset 后执行预测动作块
    G-->>E: 观测、终止和任务 success
  end
  E-->>U: 逐回合记录和平均成功率
```

命令默认回合数不是论文协议。复测要明确设 `EVAL_EPISODES=50` 或独立脚本的 `EPISODES=50`，并固定评测种子；分级校准使用峰值，不能把默认最终检查点的分数直接当论文级别。任务目录与注册表静态交叉核验均含 112 个唯一 ID，每级 28；`ReorientPen-v1` 是仓库测试注明的遥操作例外。

## 工程实践

1. 先锁定参考策略、训练预算、数据量、评测种子与成功判据，确保任务难度对照有可比性。
2. 同时发布 **任务族 × 难度** 成功率矩阵与 AL@50，不仅输出平均成功率。
3. 达成等级需从低到高逐级覆盖；某个高难任务得分很高，不能抵消大量低难任务失败。
4. 对预期硬件选择对应的真实任务进行验证；仿真难度排序不保证跨本体普适。

## 实验与评测

- **112 个任务、四级难度：** 参考策略在受控预算下校准分层，后续同协议比较不同策略。
- **AL@50 和 AL@80：** 保持覆盖率 80%，分别要求每任务 50 回合至少成功 25 次和 40 次；每级 28 个任务至少 23 个过线，且所有更易等级也须过线。
- **重复性：** 表 III 重采三种子的平均 Spearman 相关 0.958、等级一致率 96.4%；换成 π₀.₅ 或 Astra 分别降至 73.3% 和 60.9% 的等级一致率。Astra 还有最多 20 个探索回合（D20-E20），不能把不同设定的差异归为纯模型容量。
- **联合训练：** 作者在 π₀.₅ 设定下，112 任务联合微调的全体平均 8.6%，逐任务 33.5%；不是泛指任意多任务架构都会退化。
- **真机：** 八个对应操作任务各评测 50 次，难度相对顺序基本保留；不能推出全部仿真任务都有同等现实可迁移性。

## 结论

**操作基准必须交代类别分布、难度校准策略和资源预算；只看汇总成功率不足以诊断策略能力。**

1. 用分层结果定位模型能力缺口，优先分析跨等级退化而非单个最高分。
2. 准确计算 AL@50 的低层连续覆盖，不把它误作均值。
3. 把训练/示教预算作为难度定义的一部分公开。
4. 将真机结果理解为有限对应场景的验证，不能外推全部形态。
5. 使用固定版本和同初态测试；区分脚本默认回合数、峰值检查点和最终检查点。

## 与其他工作对比

| 工作 | 重点 | 解读边界 |
|---|---|---|
| ManiLadder | 分类别、难度和覆盖率评测 | 相对于校准模型和预算 |
| [操作基准审计](./paper-manipulation-benchmark-audit.md) | 语言捷径、显著性和数据来源 | 重点是评测可信度 |
| [LIBERO](./libero-benchmark.md) | 操作任务迁移与成功率 | 不提供本文同样的难度阶梯 |

## 局限与风险

任务难度是参考策略与训练资源条件化的测量，等级跨策略/跨本体不必相同。真机只验证八个对应任务。仓库依赖作者的 Genesis CUDA 分支；本次仅静态核对代码、数据布局与发布范围，未完成 GPU 重跑。模型卡报告小型流匹配只覆盖 111 项检查点，不能据此宣称所有基线均覆盖 112 项。

## 关联页面

- [2026-11-16 具身前沿 29 篇论文阅读地图](../overview/embodied-frontier-29-papers-2026-11-16.md)

- [机器人操作基准审计](./paper-manipulation-benchmark-audit.md)
- [LIBERO](./libero-benchmark.md)
- [JustRUA](./paper-justrua-robot-use-agents.md)
- [具身评测纵深 Stage 3](../../roadmap/depth-embodied-eval.md)
- [ActionCodec2 流式动作分词](./paper-actioncodec2-streaming-action-tokenizer.md) — 动作表示与推理时延优化的独立方向；在 ManiLadder 上的效果仍需同协议实验验证
- [具身模型评测基准选型](../overview/hub-embodied-eval-benchmark.md)

- [机器人操作](../tasks/manipulation.md)：了解物体操作与抓取任务。
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：对照任务设置、接口与评估指标。

## 参考来源

- [论文正文核读归档](../../sources/papers/maniladder-arxiv-2611-16374.md)
- [官网开放状态核对记录](../../sources/sites/maniladder-project.md)
- [官方代码和发布归档](../../sources/repos/maniladder-benchmark.md)

## 推荐继续阅读

- [论文 HTML](https://arxiv.org/html/2611.16374)
- [项目官网](https://maniladder-benchmark.github.io/)
