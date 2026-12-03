---
type: entity
project_id: roma-vlm-policy
arxiv: "2611.41797"
project: https://vlm-as-policy.github.io/RoMA
code: https://github.com/vlm-as-policy/RoMA
status: complete
updated: 2026-12-03
tags: [paper, simulation, vlm, robot-policy, ntu]
summary: "编码智能体先批量构建带可验证成功判据的环境，再把视觉语言模型后训练成能按反馈输出操作原语的策略。"
original:
  - ../../sources/papers/roma_vlm_policy_arxiv_2611_41797.md
sources:
  - ../../sources/papers/roma_vlm_policy_arxiv_2611_41797.md
  - ../../sources/sites/roma.md
  - ../../sources/repos/roma_vlm_as_policy.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/robot-policy-learning.md
  - ../tasks/manipulation.md
  - ./paper-real2worlds2real.md
---

# RoMA：扩展仿真环境，让视觉语言模型成为机器人策略 | RoMA: VLM as Universal Robot Policy via Environment Scaling

## 一句话定义

编码智能体先批量构建带可验证成功判据的环境，再把视觉语言模型后训练成能按反馈输出操作原语的策略。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLM | Vision-Language Model | 生成环境及直接做策略的模型 |
| SFT | Supervised Fine-Tuning | 用生成轨迹后训练 |
| RL | Reinforcement Learning | 根据仿真反馈优化策略 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 南洋理工大学（Nanyang Technological University）S-Lab |
| 作者 | Siyuan Hu、Haiwen Diao、Kairui Hu、Weichen Fan、Ziwei Liu |
| 资料 | [arXiv v1](https://arxiv.org/abs/2611.41797v1) · [官方项目页](https://vlm-as-policy.github.io/RoMA/) |

## 为什么重要

合成 5,000 个可执行环境，使用程序化检查判定机器人尝试；通过自生成轨迹监督和强化学习后训练 27B 策略。推理读图像、标定参数和机器人状态，输出离散原语并读取环境反馈。

## 核心机制与流程

1. 在 SAPIEN 中用扫描物体和可动设施拼装场景。每个环境程序分别定义初态、目标、近似却不应成功的反例，以及可自动评分的 `check()`，检查器必须通过反例测试。
2. 将编码智能体生成的尝试映射到策略可见的接口，筛出 6,835 条监督轨迹；随后用同一成功检查作为闭环 GRPO 的二值回报。
3. 推理阶段策略将 RGB 图、相机标定和本体状态结合，输出本轮操作原语；再观察执行结果作下一轮决策。没有外接检测器不等于不需要相机标定。

```mermaid
flowchart LR
    A["编码智能体写 SAPIEN 环境和成功判据"] --> V["用目标、初态与近似反例核验"]
    V --> B["筛选 6,835 条闭环轨迹"]
    B --> C["监督微调；用二值成功反馈做 GRPO"]
    C --> I["策略读取 RGB、相机标定与本体状态"]
    I --> D["选择并执行操作原语"]
    D --> F["更新环境观测"]
    F --> I
```

## 实验与评测

LIBERO-Pro 从 100 扩至 5,000 个训练环境时由 11.07% 至 56.07%；RoboLab-120 报告 472/1,200 次成功（39.3%），真机 30 次试验 76.7%。不把这些不同协议合并。

## 与其他工作对比

[对照：Real2Worlds2Real](paper-real2worlds2real.md)。Real2Worlds2Real 由实景数字孪生扩增场景；RoMA 首先扩增可执行任务和判据，再让同类视觉语言模型学习操作。无人工操作示范不等于不使用已有扫描资产或预训练模型。

## 工程实践

复现时把检验器与生成器分离，用边界和失败样例检查目标谓词；部署前校验相机标定、坐标约定及操作原语的运动限位。

## 局限与风险

官方仓库已公开 README、结果表和演示素材，许可文件为 Apache-2.0。固定版本未含环境生成、训练、服务或评测实现；模型集合公开 API 返回空项目列表。计划中的数据、权重或模拟器接口不能视为已发布。23/30 真机结果来自十项任务各三次，不等于跨机型稳定性。

### 源码运行时序图

不适用：官方仓库只发布文档和展示素材；上图是论文方法，不是可运行代码。

## 结论

环境规模与可验证反馈共同构成训练信号。

- 批量生成任务前，先用成功、初态和近似失败场景测试判据。
- 将 SAPIEN 训练与 MuJoCo、Isaac Sim、真机结果分开复核，不合并成功率。
- 部署对照应固定相机标定、原语和任务预算，并另外报告每轮模型决策延迟。

## 关联页面

- [机器人智能体框架](../methods/robot-agent-harness.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/roma_vlm_policy_arxiv_2611_41797.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.41797v1) · [PDF](https://arxiv.org/pdf/2611.41797v1) · [项目主页](https://vlm-as-policy.github.io/RoMA) · [官方发布仓库](https://github.com/vlm-as-policy/RoMA) · [论文列出的模型集合](https://huggingface.co/collections/h-siyuan/roma)

- [官方项目归档](../../sources/sites/roma.md) · [仓库及复现状态](../../sources/repos/roma_vlm_as_policy.md)

## 推荐继续阅读

- [Real2Worlds2Real](paper-real2worlds2real.md)
