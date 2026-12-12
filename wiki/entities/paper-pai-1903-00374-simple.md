---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "1903.00374"
summary: "循环收集真实游戏环境转移，训练动作条件视频预测器，在模型中用 PPO 学策略。短模拟 rollout 从已见游戏帧重启，降低视觉和动力学误差长时间积累。"
related:
  - ../methods/generative-world-models.md
  - ../methods/ai-benchmark-evaluation.md
  - ../overview/awesome-physical-ai-technology-map.md
sources:
  - ../../sources/papers/primary_pai_1903_00374.md
  - ../../sources/papers/pai_awesome_1903_00374_simple.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_1903_00374.md
---

# SimPLe · SimPLe：用从像素学习的世界模型训练 Atari 策略

## 一句话定义

循环收集真实游戏环境转移，训练动作条件视频预测器，在模型中用 PPO 学策略。短模拟 rollout 从已见游戏帧重启，降低视觉和动力学误差长时间积累。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| ALE | Arcade Learning Environment，Atari 评测环境 |
| PPO | Proximal Policy Optimization，近端策略优化 |

## 为什么重要

它将有限的真实交互和大量廉价的模型交互分开，是比较世界模型样本效率的早期参照。

## 流程总览

```mermaid
flowchart TD
    A["真实环境 env：用当前策略 π 收集观测，并入数据集 D（初始为随机 rollout）"] --> B["TRAIN_SUPERVISED：用 D 监督训练世界模型 env'"]
    B --> C["TRAIN_RL：在 env' 中用 PPO 更新 π"]
    C --> Q{"主循环结束？（共迭代 15 次）"}
    Q -- 否 --> A
    Q -- 是 --> Z["输出策略 π"]
    subgraph WM["世界模型 env'（§4）"]
        W1["输入：4 帧 + 动作"] --> W2["卷积编码 + 动作嵌入"]
        W2 --> W3["输出：下一帧 + 奖励"]
        W4["离散隐变量（bits）：推理时由辅助 LSTM 自回归生成"] --> W2
    end
    B -.-> WM
    subgraph PT["策略训练细节（§5）"]
        T1["每约 N=50 步从 D 中均匀采样起点重置 env'"] --> T2["rollout 末步奖励加上 value 函数估计"]
    end
    C -.-> PT
```

图依据：§3–5、方法算法、图 3 与附录。这是论文方法图，不是源码运行时序图。

## 评测与指标

主实验每游戏 100,000 个 agent steps（400,000 ALE 帧），覆盖 26 款游戏；模拟模型步数不计入此数字。v5 补充指出调优后的 Rainbow 可以提高结果，不能用原比较声称普遍领先。

## 工程实践

把环境交互、模型步数和训练算力分开记账；消融模拟 rollout 长度与重启分布，并在原 ALE 中报告分数而非在预测帧中打分。

## 局限与复现状态

Atari 像素预测不代表机器人刚体接触；论文引用 Tensor2Tensor 实现，但未完成固定提交与原始训练脚本对应核查。

## 与其他工作对比

与仅用实际环境交互更新策略不同，SimPLe 在由真实数据学习的游戏世界模型内额外采样。

## 结论

其贡献是控制 Atari 的真实交互预算，模型样本不能计作实际交互。

## 关联页面

- [Generative World Models (生成式世界模型)](../methods/generative-world-models.md)
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/1903.00374v5)
- [原文核对记录](../../sources/papers/primary_pai_1903_00374.md)
- [pai_awesome_1903_00374_simple.md](../../sources/papers/pai_awesome_1903_00374_simple.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/1903.00374v5)
- [Generative World Models (生成式世界模型)](../methods/generative-world-models.md)
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
