---
type: entity
project_id: roma-vlm-policy
arxiv: "2611.41797"
project: https://vlm-as-policy.github.io/RoMA
status: complete
updated: 2026-12-02
tags: [paper, simulation, vlm, robot-policy]
summary: "编码智能体先批量构建带可验证成功判据的环境，再把视觉语言模型后训练成能按反馈输出操作原语的策略。"
original:
  - ../../sources/papers/roma_vlm_policy_arxiv_2611_41797.md
sources:
  - ../../sources/papers/roma_vlm_policy_arxiv_2611_41797.md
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

## 为什么重要

合成 5,000 个可执行环境，使用程序化检查判定机器人尝试；通过自生成轨迹监督和强化学习后训练 27B 策略。推理读图像、标定参数和机器人状态，输出离散原语并读取环境反馈。

## 核心机制与流程

```mermaid
flowchart LR
    A["生成环境与判据"]
    B["验证环境并收集闭环轨迹"]
    C["监督和强化学习"]
    D["在新环境执行原语"]
    A --> B --> C --> D
```

## 实验与评测

LIBERO-Pro 从 100 扩至 5,000 个训练环境时由 11.07% 至 56.07%；RoboLab-120 报告 472/1,200 次成功（39.3%），真机 30 次试验 76.7%。不把这些不同协议合并。

## 与其他工作对比

[对照：Real2Worlds2Real](paper-real2worlds2real.md)。Real2Worlds2Real 由实景数字孪生扩增场景；RoMA 首先扩增可执行任务和判据，再让同类视觉语言模型学习操作。无人工操作示范不等于不使用已有扫描资产或预训练模型。

## 工程实践

复现时把检验器与生成器分离，用边界和失败样例检查目标谓词；部署前校验相机标定、坐标约定及操作原语的运动限位。

## 局限与风险

所列 GitHub 当前为空，论文标出的模型集合不等于已核验下载；小样本真机结果不能当作跨机型稳定性担保。

## 结论

环境规模与可验证反馈共同构成训练信号。迁移判断应分别看仿真、硬件设置和真实任务，并检查执行接口是否独立成立。

## 关联页面

- [机器人智能体框架](../methods/robot-agent-harness.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/roma_vlm_policy_arxiv_2611_41797.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.41797v1) · [PDF](https://arxiv.org/pdf/2611.41797v1) · [项目主页](https://vlm-as-policy.github.io/RoMA) · [论文列出的空仓库](https://github.com/vlm-as-policy/RoMA) · [论文列出的模型集合](https://huggingface.co/collections/h-siyuan/roma)

## 推荐继续阅读

- [Real2Worlds2Real](paper-real2worlds2real.md)
