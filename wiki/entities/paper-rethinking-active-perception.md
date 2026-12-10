---
type: entity
tags: [paper, robotics]
status: complete
project_id: rethinking-active-perception
arxiv: "2612.03306"
project: "https://leesangoh.github.io/rethinking-active-perception/"
code: "https://github.com/Leesangoh/rethinking-active-perception-code"
updated: 2026-12-05
original:
  - ../../sources/papers/rethinking-active-perception_arxiv_2612_03306.md
sources:
  - ../../sources/papers/rethinking-active-perception_arxiv_2612_03306.md
  - ../../sources/sites/rethinking-active-perception-project.md
  - ../../sources/repos/rethinking-active-perception.md
related:
  - ../methods/robot-visual-perception.md
  - ../methods/vla.md
summary: "用冻结 VLM 描述证据缺口、选择相机或交互动作、预测并复核结果，再决定继续探索还是作答。"
---

# 用冻结视觉语言模型重新审视主动感知（Rethinking Active Perception with Passive VLMs）

Sangoh Lee、Sangwoo Mo、Wook-Shin Han（POSTECH），[arXiv:2612.03306v1](https://arxiv.org/abs/2612.03306v1)，2026-12-02 提交。

## 一句话定义

用冻结 VLM 描述证据缺口、选择相机或交互动作、预测并复核结果，再决定继续探索还是作答。

## 英文缩写速查

| 缩写 | 英文全称 | 文中含义 |
|---|---|---|
| VLM | Vision-Language Model | 同一冻结模型负责探索与解读 |

## 为什么重要

主动寻找证据不同于在给定参考图像后解答；分开计量有助区分选错视点、执行失败及看到证据后推理错。

## 核心机制

模型收到问题、图像、有限历史和执行反馈。Goals/review 要求先写观察目标、预期结果，再复核所得画面；探索时不提前提交答案。执行器只执行请求，不替模型选操作目标。Answer-only 用已有探索视图重放解读；GT 是预先选出的证据视图，不是给模型真值答案。

```mermaid
flowchart LR
  N0["问题与当前观测"]
  N1["选择需要补足的证据"]
  N2["移动或交互"]
  N3["检查新观测"]
  N4["继续探索或答题"]
  N0 --> N1 --> N2 --> N3 --> N4
```

## 工程实践

固定源码覆盖 ESI-Bench 仿真，按题运行 pipeline.run_one，可重用同场景；保存问题结果供 evaluation 评分。依赖经固定版本的 ESI-Bench 和 OmniGibson，以及 OpenAI 兼容的模型服务；不是可直接部署真机的控制包。

## 源码运行时序图

[公开源码](https://github.com/Leesangoh/rethinking-active-perception-code/tree/f88cb53fe8a31fa84a72eee2d1b7903ae3adc591)的运行主链：

```mermaid
sequenceDiagram
  participant B as run_manifest.py
  participant P as active_explore pipeline
  participant E as OmniGibson
  participant M as 冻结视觉语言模型
  B->>P: parse_args 后调用 run_one
  P->>E: 加载或复用场景
  loop 直到提交答案或耗尽预算
    P->>M: 问题 图像 历史和反馈
    M-->>P: 动作或答案
    opt 请求动作
      P->>E: 执行动作
      E-->>P: 新观测和执行反馈
    end
  end
  P-->>B: 写出每题结果供评分
```

## 对比与评测

表 1 用 758 道场景留出题对比不同探索方式。表 2 用总计 2,420 题、17 类任务，Qwen3.8-27B 的宏平均准确率 72.8%，GT 73.5%；Muse Glimmer-30B 分别 68.3%、70.8%。真机 8 类共 160 题，主动观察 66.9%，初始视角 24.4%，人工提供的参考视角 71.9%；这些是问答而不是操作成功率。

## 局限

论文筛掉存在位置偏置、场景不一致、物理不稳定等问题的题型；动作接口及预算是实验条件，不能推为通用机器人策略。未复跑仿真或真机。

## 结论

主动寻找证据不同于在给定参考图像后解答；分开计量有助区分选错视点、执行失败及看到证据后推理错。

## 关联

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [vla](../methods/vla.md)

## 参考来源

- [原文归档](../../sources/papers/rethinking-active-perception_arxiv_2612_03306.md) · [HTML](https://arxiv.org/html/2612.03306v1) · [PDF](https://arxiv.org/pdf/2612.03306v1)
- [项目归档](../../sources/sites/rethinking-active-perception-project.md) · [源码归档](../../sources/repos/rethinking-active-perception.md)

## 推荐继续阅读

- 使用 [相关方法](../methods/robot-visual-perception.md) 区分论文假设与实际部署条件。
