---
type: entity
project_id: dreamer-v1-1912-01603
tags: ["paper", "world-model", "model-based-rl", "dreamer", "hmi-papers"]
status: complete
updated: 2027-01-02
arxiv: "1912.01603"
code: https://github.com/danijar/dreamer
venue: "ICLR 2020"
summary: "Dreamer（HMI P064）：从历史学习潜在转移，再在短时想象轨迹中训练 Actor-Critic，从而用更少真实交互学习像素控制行为。"
related:
  - ./paper-sa-2010-02193-dreamerv2-mastering-atari-with-discrete-world-mo.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../concepts/latent-imagination.md
  - ./paper-shenlan-wm-13-dreamerv3.md
  - ./paper-planet-latent-dynamics.md
  - ../methods/generative-world-models.md
  - ../entities/humanoid-motion-intelligence.md
original:
  - ../../sources/papers/dreamer_arxiv_1912_01603_v3.md
sources:
  - ../../sources/papers/dreamer_arxiv_1912_01603_v3.md
  - ../../sources/papers/rcl_awesome_wam_ref_23813a5cbed0b2b6d37e_dream-to-control-learning-behaviors-by-l.md
  - ../../sources/papers/hmi_p064_dreamer-latent-imagination.md
  - ../../sources/repos/humanoid-motion-intelligence.md
authors:
  - "Danijar Hafner"
  - "Timothy Lillicrap"
  - "Jimmy Ba"
  - "Mohammad Norouzi"
institutions: [utoronto, google, google-deepmind]
---

# Dreamer: Dream to Control / 潜在想象学习控制

**Dreamer**（*Dream to Control: Learning Behaviors by Latent Imagination*，2019，[arXiv:1912.01603](https://arxiv.org/abs/1912.01603)）收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P064**，主分类为 **世界模型、VLA与Agent**。本文为同一论文的统一详情节点，兼容 HMI P064 与 RCL Foundational work 第 157 项两条策展入口；机制和量化结果以作者原文为准。

> 署名核对（2027-01-02）：[arXiv:1912.01603v3 原文首页](https://arxiv.org/html/1912.01603v3)（[作者元数据](https://arxiv.org/abs/1912.01603v3)）。署名机构：University of Toronto；Google Brain；DeepMind（原文历史名称）。按论文署名保留机构名称；不把资助、机器人平台或独立研究者作机构。

## 一句话定义

从历史学习潜在转移，再在短时想象轨迹中训练 Actor-Critic，从而用更少真实交互学习像素控制行为。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RSSM | Recurrent State-Space Model | 潜在动力学骨干 |
| MBRL | Model-Based RL | 在想象轨迹中更新策略 |
| VAE | Variational Autoencoder | 观测编码相关结构 |
| WM | World Model | 世界模型总称 |

## 为什么重要

- 世界模型包含图像编码/重建、RSSM潜转移和奖励预测。它用replay buffer中的真实序列训练，不依赖actor对世界的猜测当监督信号。学行为时固定世界模型，从编码后的真实潜状态出发，actor采样动作，RSSM预测后续状态和奖励，critic估计每个状态的长期价值。因此世界模型学“动作会把世界带到哪里”，actor学“为了高回报应该选哪个动作”，两者不是一个损失。
- 在 HMI 六条技术路线中属于 **世界模型、VLA与Agent**，补齐「总索引有条目、本库无下钻页」的缺口。
- 与相邻方法对照时，优先看问题设定与接口，而不是只记算法名。

## 核心信息

| 字段 | 内容 |
|------|------|
| HMI ID | P064 |
| 出处 | 2019 年首次预印本 · ICLR 2020 |
| 分组 | 世界模型、VLA与Agent |
| 开源状态 | 已开源（danijar/dreamer） |
| 原文 | https://arxiv.org/abs/1912.01603 |

## 核心原理

PlaNet有了潜动力学，但在环境的每一步仍要用 CEM 反复评估候选动作序列。Dreamer的改变是把这项在线搜索成本提前到训练阶段：它从真实经验学RSSM，再从经验对应的潜状态出发，在模型里想象大量未来，训一个actor和critic。真正与环境交互时，只需前向跑actor，不做规划搜索。

### 流程直觉

```mermaid
flowchart LR
  A["环境观测与经验回放"] --> B["RSSM 后验编码与预测学习"]
  B --> C["潜状态为起点，用先验想象轨迹"]
  C --> D["λ-return 与价值梯度训练 Actor-Critic"]
  D --> E["Actor 直接输出动作"]
  E --> A
```

§3–4 和附录 A：连续控制采用 30 维对角高斯随机潜状态，想象视界 H=15；λ=0.95。世界模型参数不随 actor 目标更新，但计算梯度穿过可微动力学。离散任务配方 H=10，不能沿用所有连续控制参数。

## 工程实践

真实环境每产生新图像、动作和奖励，就写入replay并继续更新世界模型；执行时历史经后验编码成当前belief，actor直接输出下一动作。与PlaNet不同，部署没有CEM内循环，重新适应环境主要依靠belief被新观测修正，以及后续训练用新数据更新模型和actor。单个episode内actor不会临时搜索一条全新计划。

| 检查项 | 建议 |
|--------|------|
| 一手来源 | 回 arXiv / DOI / 项目页核对数值与声明 |
| 开源边界 | 已开源（danijar/dreamer） |
| 本库定位 | 详情编译页；深入公式与实验表读原文 |

## 源码运行时序图

静态对照[官方 dreamer.py](https://github.com/danijar/dreamer/blob/56d4d444dfd0582b0e79dab80aebbea74c0ce40d/dreamer.py)。

```mermaid
sequenceDiagram
  participant Main as main
  participant Env as tools.simulate / 环境
  participant Agent as Dreamer
  participant Replay as 经验序列数据集
  Main->>Env: 随机策略预填充
  loop 训练与采集
    Main->>Env: 调用 simulate
    Env->>Agent: 传入新观测与循环状态
    Agent->>Replay: 达到更新间隔时取一批序列
    Agent->>Agent: train 和 _imagine_ahead
    Agent-->>Env: policy 输出动作与新状态
  end
```

## 实验与评测

图 6／附录 G 的 20 项像素连续控制，5 个随机种子：Dreamer 500 万环境步平均 823.39，PlaNet 同等步数 332.97，D4PG 用 1 亿步为 786.32；D4PG 对照未列两项 Quadruped 成绩，不把汇总当成每项都领先。连续配方 H=15 与离散任务 H=10 分开。 Appendix G 的对照分别读取原论文基线，不能把训练步数、观测形式与覆盖任务视作对等；没有物理真机验证。

## 结论

**Dreamer 将在线动作搜索换成在潜空间中训练行为，真实交互时使用 actor 前向。世界模型质量、策略梯度与评估步数应分别核对；不能将像素仿真成绩视为物理机器人的样本效率。**

## 局限与风险

- 若只把H步内预测奖励相加，策略会短视；H过长又会让模型误差积累。Dreamer使用lambda return，把不同n-step预测和末端critic价值加权组合，用价值函数补上想象地平线之后的回报。critic回归这个目标，actor则将价值梯度穿过奖励模型和可微的RSSM转移反传回动作。这与PPO用环境采样轨迹做优势估计不同：Dreamer的actor更新大部分发生在学得模型中。
- 勿把 HMI 解读中的工程判断直接写成论文作者承诺。
- 经典控制论文与现代 RL/VLA 论文的「可复现」标准不同，选型时分开评估。

## 与其他工作对比

| 维度 | 本工作（Dreamer） | [PlaNet](paper-planet-latent-dynamics.md) | [DreamerV3](paper-shenlan-wm-13-dreamerv3.md) | [生成式世界模型](../methods/generative-world-models.md) |
|------|------------------|------------------------------------------|-----------------------------------------------|--------------------------------------------------------|
| 方法族 | RSSM 潜动力学 + 想象轨迹中训 actor-critic | RSSM 潜动力学 + 在线 CEM 规划 | 与 Dreamer 同族，工程化到单套超参跨任务 | 世界模型方法总述（含 RSSM/生成路线） |
| 决策方式 | 部署时前向 actor，无在线搜索 | 每步用 CEM 搜索上千组动作 | 同 Dreamer，纯 actor 前向 | 视具体方法而定 |
| 长时回报 | λ-return + critic 补想象地平线外价值 | 规划窗口内累计模型预测奖励 | 沿用 λ-return，加符号变换稳定跨域 | 依赖世界模型预测误差控制 |
| 关系/取舍 | 把 PlaNet 的在线搜索成本前移到训练 | 无需学策略，但每步在线搜索昂贵 | Dreamer 的后继，扩到 150+ 任务 | 本页是该族的一个具体实例 |

## 关联页面

- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [latent-imagination](../concepts/latent-imagination.md)
- [paper-shenlan-wm-13-dreamerv3](./paper-shenlan-wm-13-dreamerv3.md)
- [paper-planet-latent-dynamics](./paper-planet-latent-dynamics.md)
- [generative-world-models](../methods/generative-world-models.md)

## 2026-12-25 基础文献复核

原版 Dreamer 2019 预印本、ICLR 2020，arXiv v3 20页；其连续潜变量 RSSM 与想象中的可微 actor 梯度，需和 V2 的离散潜变量、V3 的跨域稳健化、[V4 的离线 Transformer 世界模型](./paper-sa-2509-24527-dreamerv4-training-agents-inside-of-scalable-wor.md) 分开理解。本次重新下载 v3 并复核已有正文与附录档案，未重新训练。

## 参考来源

- [作者原文与固定源码核对](../../sources/papers/dreamer_arxiv_1912_01603_v3.md)
- [RCL 策展来源](../../sources/papers/rcl_awesome_wam_ref_23813a5cbed0b2b6d37e_dream-to-control-learning-behaviors-by-l.md)；继续查阅 [RCL 技术地图](../overview/rcl-awesome-wam-technology-map.md)。

- [sources/papers/hmi_p064_dreamer-latent-imagination.md](../../sources/papers/hmi_p064_dreamer-latent-imagination.md)
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)

## 推荐继续阅读

- [arXiv:1912.01603](https://arxiv.org/abs/1912.01603)
- [代码](https://github.com/danijar/dreamer)
- [HMI 逐篇解读 P064](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P064.md)
