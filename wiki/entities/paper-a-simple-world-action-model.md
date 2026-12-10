---
type: entity
title: "A Simple World Action Model（FAR）｜用冻结视觉特征直接回归动作块"
project_id: a-simple-world-action-model-far
arxiv: "2612.07966"
project: https://haodong2000.github.io/FAR/
code: https://github.com/adobe-research/ASimpleWAM
code_scope: FAR/
project_distinction: "同仓的 L1FT 对已预训练的 WAM 做单步后训练；FAR 则冻结视觉预训练底座，从头训练直接回归的独立动作头。"
tags: [paper, wam, manipulation, imitation-learning, action-chunking]
status: complete
updated: 2026-12-08
summary: "FAR 冻结视觉底座，只以 L1 监督训练任务 ID 条件的动作头，单次前向回归动作块；已见任务中检验未来想象、视觉微调及迭代去噪是否必要。"
original:
  - ../../sources/papers/a-simple-world-action-model.md
  - ../../sources/repos/adobe-asimplewam-far.md
sources:
  - ../../sources/papers/a-simple-world-action-model.md
  - ../../sources/repos/adobe-asimplewam-far.md
related:
  - ../methods/action-chunking.md
  - ../methods/behavior-cloning.md
  - ../tasks/manipulation.md
  - ../overview/rcl-awesome-wam-technology-map.md
---

# A Simple World Action Model（FAR）｜用冻结视觉特征直接回归动作块

## 一句话定义

FAR（Feature-to-Action Regression）以当前 RGB 和已知任务 ID 为输入，冻结预训练视觉编码器，只训练动作头，一次前向直接预测整段动作。

## 英文缩写速查

| 缩写 | 英文 | 本文含义 |
|---|---|---|
| FAR | Feature-to-Action Regression | 视觉特征到动作的直接回归 |
| WAM | World Action Model | 以视觉世界建模为动作预测提供能力的模型族 |
| AdaLN | Adaptive Layer Normalization | 向动作 Transformer 注入任务条件 |
| P50 | 50th Percentile | 延迟中位数，不是最坏时延 |

## 为什么重要

对已知任务，[动作块](../methods/action-chunking.md)的下一段未必需要先生成未来画面。FAR 提供了一个干净的 [行为克隆](../methods/behavior-cloning.md) 对照，帮助判断 [机器人操作](../tasks/manipulation.md) 的瓶颈来自视觉表征、控制重规划，还是扩散推理。

## 核心机制

- 多层冻结视觉表征先经融合变成视觉 token；任务 ID 变成任务嵌入，不是自由语言开放词表。
- 在视觉 token 后拼接空动作 token，使用带 RoPE 和 AdaLN 的动作 Transformer；末端 token 经预测头给出整段动作。训练只最小化动作 L1 误差，不做未来帧监督，也不反传更新视觉底座。
- 运行只执行动作块前缀，再用当前图像重规划；论文另用固定形状 CUDA Graph 和选择性编译降低 kernel 启动开销。

```mermaid
flowchart LR
  I["当前 RGB"] --> E["冻结视觉编码器"]
  E --> F["融合多层视觉特征"]
  T["已知任务 ID"] --> D["任务条件动作 Transformer"]
  F --> D
  Z["空动作 token"] --> D
  D --> A["一次前向得到动作块"]
  G["示范动作"] --> L["训练仅用 L1 动作误差"]
  A --> L
```

## 工程实践

### 源码运行时序图

用公开实现对比时固定权重、任务清单、执行前缀、精度和计时口径。入口 `FAR/eval.py` 以案例清单和配置建立仿真与策略；以下时序跟踪公开源码在队列耗尽时的通用推理分支，不代表整套真机部署。

```mermaid
sequenceDiagram
  participant E as eval.py 与仿真适配器
  participant P as far/policy.py
  participant M as FrozenEncoder 与 ActionHead
  E->>P: 新回合重置队列与任务
  loop 仿真控制
    E->>P: 请求控制步
    alt 队列无剩余动作
      P->>M: 当前图像与任务索引
      M-->>P: 归一化动作块
      P->>P: 反归一化并将执行前缀入队
    end
    P-->>E: 取出下一步动作
    E->>E: 仿真执行并记录结果
  end
```

## 实验与评测对比

| 场景 | 作者报告 | 注意 |
|---|---|---|
| LIBERO | I-JEPA-H 平均 98.50%，Long 96.00% | 最强对照平均 98.80%，Long 可达 98.00% |
| RoboTwin 2.0 | DINOv3-H+ 平均 93.00% | 50 个任务、Clean/Random 各 100 个固定案例 |
| Unitree G1 传送带 | 6 cm/s 时最佳 FAR 12/20；FastWAM 与 π₀.₅ 0/20 | 各方法按自身流程用 50 条示范微调，非零样本 |
| H100 硬件加速 | LIBERO 5.70 ms、RoboTwin 2.0 5.72 ms | P50、预计算任务条件且不含 I/O，不等同上述真机闭环指标 |

## 结论

在见过的任务上，强视觉表征加单步动作回归值得作为默认基线；先测这个基线，再判断未来预测或多步去噪的收益。

## 局限与风险

- 对陌生任务、开放指令和需要历史记忆的任务，不足以宣称单帧视觉特征就够用；LIBERO 长程结果也不是最佳。
- 官方公开 `FAR/` 训练和仿真评测工具及部分模型产物，源码适用非商业研究许可；不把同仓 `L1FT/` 当作本论文实现。此次未运行 GPU 或真机。

## 关联页面

- [动作块](../methods/action-chunking.md) · [行为克隆](../methods/behavior-cloning.md) · [WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)。

## 参考来源

- [论文与实验口径](../../sources/papers/a-simple-world-action-model.md) · [固定源码与许可](../../sources/repos/adobe-asimplewam-far.md)。

## 继续阅读

- [FAR 项目](https://haodong2000.github.io/FAR/) · [FAR 检查点](https://huggingface.co/haodongli/FAR)。
