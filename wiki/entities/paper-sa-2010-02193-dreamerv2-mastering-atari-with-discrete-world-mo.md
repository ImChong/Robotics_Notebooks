---
type: entity
project_id: dreamer-v2-2010-02193
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2010.02193"
venue: "ICLR 2021"
code: https://github.com/danijar/dreamerv2
summary: "Masters Atari with discrete world models."
related:
  - ./paper-dreamer-latent-imagination.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/dreamerv2_arxiv_2010_02193_v4.md
sources:
  - ../../sources/papers/dreamerv2_arxiv_2010_02193_v4.md
  - ../../sources/papers/rcl_awesome_wam_ref_e1815cc67e6f9fc2bb7e_mastering-atari-with-discrete-world-mode.md
  - ../../sources/papers/sun_awesome_wm_2010_02193_dreamerv2-mastering-atari-with-discrete.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
authors:
  - "Danijar Hafner"
  - "Timothy Lillicrap"
  - "Mohammad Norouzi"
  - "Jimmy Ba"
institutions: [google, google-deepmind, utoronto]
---

# DreamerV2: Mastering Atari with Discrete World Models / 用离散世界模型掌握 Atari

**DreamerV2: Mastering Atari with Discrete World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 234/571** 篇，分组 **71 Classic Series**。本页为同一论文的统一详情节点，并保留 RCL Awesome WAM Foundational work 第 164 项入口。

> 署名核对（2027-01-02）：[arXiv:2010.02193v4 作者元数据](https://arxiv.org/abs/2010.02193v4)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2010.02193v4) 中明确匹配的已注册机构：Google Research、DeepMind、University of Toronto。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

以分类潜变量和 KL 平衡训练离散 RSSM，使用想象轨迹训练 Actor-Critic，在 Atari 图像环境中评估。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- 把潜在想象从较简单的视觉控制推进到 Atari 55 游戏，并区分离散动作与连续动作中的策略梯度路径。
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  ENV["环境（Atari 图像 x_t、奖励、折扣）"] --> DATA["经验数据集：x、a、r、γ 序列"]
  DATA --> WM["世界模型学习：CNN 编码器 + RSSM（GRU 确定性状态 h_t，32×32 类别随机状态 z_t）"]
  WM --> HEADS["预测头：图像 / 奖励 / 折扣；KL 损失（KL balancing）训练先验"]
  WM --> IMG["想象：从后验状态出发，用先验 transition predictor 在潜空间展开 H=15 步"]
  IMG --> AC["Actor 采样动作，Critic 回归 λ-target"]
  AC --> ACT["Actor 损失：Reinforce（Atari）/ 动力学反传（连续控制）+ 熵正则"]
  ACT --> EXEC["在真实环境中执行 Actor"]
  EXEC --> ENV
```

图依据：论文 §2、§2.1（Fig.2 世界模型学习）、§2.2（Fig.3 Actor-Critic 学习）；训练循环依据 §2 开头“学习世界模型、在想象序列中学习 actor 与 critic、执行 actor 扩充经验”。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 234/571 |
| 分组 | 71 Classic Series |
| 出处 | arXiv 2020 |
| 论文 | <https://arxiv.org/abs/2010.02193> |
| 代码/项目 | <https://github.com/danijar/dreamerv2> |

## 核心机制

- **世界模型（§2.1）**：GRU 确定性状态加 32 组、每组 32 类的随机状态；前向用 one-hot 分类采样，世界模型训练反向采用直通梯度。联合预测图像、奖励和折扣。
- **KL 平衡（§2.1）**：双项分别停止后验或先验梯度，α=0.8，使先验更积极拟合看过观测的后验，避免仅通过提高后验熵减小差异。
- **行为学习（§2.2、附录 D）**：从经验后验起点展开 H=15 的潜在轨迹，critic 用 λ-return，Atari actor 用 REINFORCE 与熵正则；连续像素 Humanoid 的附录实验改用动力学反传。

## 工程实践

[官方 train.py](https://github.com/danijar/dreamerv2/blob/07d906e9c4322c6fc2cd6ed23e247ccd6b7c8c41/dreamerv2/train.py) 将训练环境步注册为回放写入与学习回调；[agent.py](https://github.com/danijar/dreamerv2/blob/07d906e9c4322c6fc2cd6ed23e247ccd6b7c8c41/dreamerv2/agent.py) 中世界模型和行为更新分别执行。作者报告在单 V100、单环境实例上用不到十天完成 2 亿环境步；约 4680 亿潜状态是模型内部想象，不是额外环境交互。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant D as train_driver
  participant R as train_replay
  participant A as Agent
  participant W as WorldModel
  participant B as ActorCritic
  D->>R: on_step 保存经验
  D->>A: 学习回调取经验批次
  A->>W: train 更新模型并返回后验
  A->>B: train 更新行为
  B->>W: imagine 从后验展开先验轨迹
  W-->>B: 潜状态与折扣
  B->>B: 更新 actor 与 critic
  D->>A: policy 获取下一步动作
```

## 评测与指标

表 1 比较 55 款 Atari、2 亿环境步、sticky actions；DreamerV2 的玩家归一化中位数 2.15、裁剪纪录均值 0.28，IQN 为 1.29 与 0.21。表 2 使用稍早版，离散 vs 高斯 42/8/5，KL 平衡 vs 普通 KL 44/6/5（胜/负/平）。附录 A 是 21 维连续动作的像素仿真，不是真机。

## 与其他工作对比

- [DreamerV1](./paper-dreamer-latent-imagination.md) 的随机状态是对角高斯，连续控制使用解析价值梯度穿过可微模型；DreamerV2 的 Atari 配方将潜变量换为离散类别，并在策略侧采用 REINFORCE。这不是只把 V1 换到一个游戏环境。
- 相比表 1 的 Dopamine IQN／Rainbow，DreamerV2 在四种汇总指标上都更高；不等于每个游戏领先，更不等于超越人类世界纪录。

## 局限

聚合结果对归一化、裁剪和离群游戏敏感，消融不得与表 1 完整设置直接拼表；作者以 Video Pinball 的单像素球说明重建表征可能漏掉任务关键线索。实验为图像 Atari 和像素仿真，不能代替机器人真机复现。

## 结论

离散潜在想象能在同一 Atari 协议下超越表 1 的单 GPU 基线；部署选型还需区分真实互动预算、动作空间和想象模型偏差。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 2026-12-25 基础文献复核

2020 arXiv 预印本、ICLR 2021；V2 将 V1 连续潜变量换作 categorical stochastic RSSM，KL balancing 与 straight-through 离散采样，不等同于 V3 的 symlog/twohot/return normalization，也不是 [V4 离线数据训练](./paper-sa-2509-24527-dreamerv4-training-agents-inside-of-scalable-wor.md)。本次取得 v4 26页 PDF，前次完整附录核读档案仍为依据。

## 参考来源

- [作者原文与固定源码核对](../../sources/papers/dreamerv2_arxiv_2010_02193_v4.md)
- [RCL 策展来源](../../sources/papers/rcl_awesome_wam_ref_e1815cc67e6f9fc2bb7e_mastering-atari-with-discrete-world-mode.md)；继续查阅 [RCL 技术地图](../overview/rcl-awesome-wam-technology-map.md)。

- [`sources/papers/sun_awesome_wm_2010_02193_dreamerv2-mastering-atari-with-discrete.md`](../../sources/papers/sun_awesome_wm_2010_02193_dreamerv2-mastering-atari-with-discrete.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2010.02193>
- [arXiv v4 PDF](https://arxiv.org/pdf/2010.02193v4)

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2010.02193)
