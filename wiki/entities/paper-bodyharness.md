---
type: entity
project_id: bodyharness
arxiv: "2612.16041"
status: complete
updated: 2026-12-12
tags: [paper, humanoid, loco-manipulation, world-model, whole-body-control]
original:
  - ../../sources/papers/bodyharness_arxiv_2612_16041.md
sources:
  - ../../sources/papers/bodyharness_arxiv_2612_16041.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/loco-manipulation.md
summary: "BodyHarness 让预训练视觉语言模型调度共享控制器骨干的全身运动专家，并在精细操作前用同一可微世界模型预演和修正动作。"
---

# BodyHarness：高效构建通用人形机器人自主系统 | BodyHarness: An Efficient Path Toward General-Purpose Humanoid Autonomy

Zhen Yang 等，香港中文大学（深圳）、跨维智能（DexForce Technology）、香港大学、哈尔滨工业大学（深圳）；arXiv:2612.16041v1，2026 年 12 月 10 日提交。

## 一句话定义

上层视觉语言模型负责看场景、拆任务和选技能；下层用共享骨干的专用策略做全身控制。遇到精细抓取时，系统先用学习到的动力学模型预演，再视情况修改运动 token。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| VLM | Vision-Language Model | 从视觉和指令提取场景信息，编排技能 |
| iGPC | Imagination-trained Generative Pre-trained Controller | 使用可微动力学模型训练的生成式全身控制器 |
| FSQ | Finite Scalar Quantization | 将参考运动编码成有限级别的离散 token |
| PPO | Proximal Policy Optimization | 按任务奖励优化专家适配器 |

## 为什么重要

「取桌上的物品」需要决定走到哪里、用什么姿态抓取，以及怎样把物品交给人。BodyHarness 不让大模型直接输出高频关节命令：它为可调用的技能填场景参数，运动专家再把目标转换为全身动作。这样可以保留高层的组合能力，又不必为每个技能复制整套控制器。

## 核心机制

1. **训练共享运动骨干。** 用仿真轨迹拟合可微世界模型，在模型中展开预测，把跟踪误差反传到 FSQ 编码器和动作解码器；再用离散运动 token 训练自回归预测器。
2. **训练技能适配器。** 冻结共享骨干，对每种技能训练约 30 MB 的任务适配器；有示例时可先监督初始化，再用 PPO。对世界模型未覆盖的动作，作者会同时更新世界模型。约 100 A800 GPU 小时指共享运动骨干及适配器训练，不含预训练 VLM。
3. **执行时按需预演。** 对需要精度的子任务，系统预测候选动作的轨迹并判断约束和子目标是否满足；未通过时，VLM 提出少量相邻量化级别的 token 修改，再重算轨迹。通过后只执行短前缀并用新观测重规划。论文允许超时后选择已评估的最高分候选，因此这不是硬安全门。

```mermaid
flowchart TD
    A["指令、RGB-D 与本体观测"] --> B["VLM 拆分子目标并填写技能参数"]
    B --> C["iGPC 专家生成离散运动 token"]
    C --> D{"是否需要精细修正"}
    D -->|否| H["解码并执行"]
    D -->|是| E["在世界模型中预演并评分"]
    E --> F{"满足条件或达到预算"}
    F -->|继续搜索| G["VLM 提议稀疏 token 修改"]
    G --> E
    F -->|选择候选| H
    H --> I["读取新观测并更新子目标"]
    I --> B
```

## 实验与证据

| 评测 | 论文 v1 所报结果 | 适用范围 |
|---|---|---|
| SIMPLE 仿真 | 五项 149/150（99.3%）；留出的弯腰拾取 29/30（96.7%） | 其余四项调过任务阶段参数，技能直接观察机器人和物体状态；不是全项零样本，也不是端到端 RGB-D 同设对照 |
| 实体机器人四项 | 正文写 34/40（85%）；表 I 四项分别 9/10、8/10、10/10、8/10，相加为 35/40，表的总行仍写 85% | 原文 v1 自相矛盾，确切成功次数待作者澄清；真机为自研灵巧手机体，运动专家在机外运行，经 Wi-Fi 发送命令 |
| MuJoCo 桌面抓取消融 | 直接执行 35%，VLM 引导的 token 修正 85%；图 4 的 200 ms 回放中，末端距目标 53.1 mm 对 15.2 mm | 仿真消融，不是上述真机结果，也不是 200 ms 推理延迟 |

## 与原始 GPC 对比

两者都用离散运动 token 和状态条件解码器。原始 GPC 在物理仿真中展开跟踪，BodyHarness 用学习到的动力学模型做可微展开，还加了面向子任务的适配器与高层调度。表 II 的 GPC 五项平均为 21.4%，但该表引的是 SIMPLE 公布的结果，不是只替换世界模型的消融；不能把 99.3% 与 21.4% 的差值全部归因于可微展开。

## 工程实践与局限

- 复核时先分别检查技能组合、低层控制和可选预演。真机与仿真使用的末端执行器和观测条件不同，不直接合并计算成功率。
- 所谓换机体的「高效路径」是为新机体训练共享控制器的做法，不表示同一组参数已在多种机体上零样本迁移。
- 未核实公开实现、权重或训练数据。流程图反映论文机制，不是从可运行源码提取的时序；未进行复现。

## 结论

BodyHarness 的关键是让同一个可微动力学模型既服务运动技能训练，也服务部署时的动作预演。评测最值得关注的是留出任务能否靠重组现有技能完成，而不是把五项仿真平均或真机小样本外推为通用自主性。

## 关联页面

- [Agentic 操作策略](../methods/agentic-manipulation-policies.md)：比较上层选技能与下层产生动作的接口。
- [移动操作](../tasks/loco-manipulation.md)：理解走、停、抓与交接的全身协调要求。
## 参考来源

- [论文原文归档](../../sources/papers/bodyharness_arxiv_2612_16041.md) · [arXiv PDF](https://arxiv.org/pdf/2612.16041v1) · [HTML](https://arxiv.org/html/2612.16041v1)。

## 推荐继续阅读

先看原文图 2 和 §III-B，区分训练时的可微展开和执行时的候选预演；再对照 §IV-A 与表 I 核对真机统计，并用 §IV-B 确认哪项仿真任务真正留出。
