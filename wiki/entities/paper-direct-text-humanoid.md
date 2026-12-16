---
type: entity
project_id: direct-text-humanoid
arxiv: "2612.22772"
project: https://neu-3dvi.github.io/DIRECT/
code: https://github.com/neu-3dvi/DIRECT
tags: [paper, whole-body-control]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/direct-text-humanoid-arxiv-2612-22772.md
sources:
  - ../../sources/papers/direct-text-humanoid-arxiv-2612-22772.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
summary: "学习的动力学模型让闭环动作后果参与训练；额外的 Motion RDM 是表示空间的生成阶段，而不是底层教师跟踪器。发布仓中的 infer.py 是仿真验证入口。"
---

# 从文本直接生成闭环人形动作 | Direct Text-Driven Humanoid Control as Motion Diffusion

## 一句话定义

学习的动力学模型让闭环动作后果参与训练；额外的 Motion RDM 是表示空间的生成阶段，而不是底层教师跟踪器。

## 英文缩写速查

- **RDM**（Representation Diffusion Model）：在学到的动作表征上运行的扩散模型。

## 为什么重要

文本对齐好的动作片段未必能在真实动力学扰动下维持；需要把执行反馈接回模型。

## 核心机制

学习的动力学模型让闭环动作后果参与训练；额外的 Motion RDM 是表示空间的生成阶段，而不是底层教师跟踪器。发布仓中的 infer.py 是仿真验证入口。

```mermaid
flowchart LR
    A["文本条件与带噪动作表征"] --> B
    B["去噪器生成运动特征"] --> C
    C["闭环头结合本体反馈出动作"] --> D
    D["执行并更新状态"]
```

## 实验与评测

表 4：零噪声、无跟踪专门微调的 G1 仿真跟踪成功率 99.3%；局部 MPJPE 21.0 mm、SONIC 对照 28.7 mm。论文还展示 G1 真机迁移，不能把仿真跟踪率当真机文本成功率。

## 与其他工作对比

对比先文本生成参考再交给独立策略跟踪的方案，DIRECT 把本体闭环放进动作生成；文本对齐、跟踪误差、机体物理指标应分别验收。未验证公开真机驱动。

## 源码运行时序

静态核对 direct/infer.py、direct/mdp.py、direct/env.py；本次未运行。

```mermaid
sequenceDiagram
    participant E as 评测入口
    participant P as 策略与仿真
    E->>P: 读取模型、文本条件及初态
    P-->>E: features 计算去噪运动特征
    E->>P: 每步以最新本体反馈调用 act
    P-->>E: env.step 推进仿真并记录
```

## 工程实践

先用推理记录和跟踪指标复查，再与真机展示分开。

## 局限

仿真跟踪指标不是任意命令的真机成功率。

## 结论

学习的动力学模型让闭环动作后果参与训练；额外的 Motion RDM 是表示空间的生成阶段，而不是底层教师跟踪器。

## 推荐继续阅读

复查方法、表 1–5 和真机实验。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [方法入口](../methods/whole-body-motion-tracking.md)
- [应用与验证](../tasks/loco-manipulation.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.22772v1) · [作者项目页](https://neu-3dvi.github.io/DIRECT/) · [源码快照](https://github.com/neu-3dvi/DIRECT/tree/7180039c3b543d2704be004c6830275291ea5c29)（MIT，查 direct/infer.py、direct/mdp.py、direct/env.py）
- [核查归档](../../sources/papers/direct-text-humanoid-arxiv-2612-22772.md)
