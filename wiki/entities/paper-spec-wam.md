---
type: entity
project_id: paper-spec-wam
arxiv: "2612.29141"
status: complete
updated: 2026-12-20
tags: [robotics, generative-world-models, inference]
summary: "在动作执行和扩散去噪两个时间轴上推测计算，用真实观测检查候选，减少反馈到动作的延迟。"
original: ../../sources/papers/paper-spec-wam.md
sources:
  - ../../sources/papers/paper-spec-wam.md
related:
  - ../methods/action-chunking.md
  - ../methods/generative-world-models.md
  - paper-openwam.md
  - paper-fast-wam.md
---

# Spec-WAM：真实反馈校验的推测推理 / Spec-WAM: Efficient World-Action Models with Feedback-Grounded Speculative Inference

## 一句话定义

让预训练 WAM 在当前动作块执行时预算下一段视频和动作，收到新观测后验证并复用候选，否则按真实观测恢复推理；不需要为加速另训一个草稿模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| WAM | World Action Model | 世界动作模型 |
| FR3 | Franka Research 3 | 真机机械臂 |
| GPU | Graphics Processing Unit | 图形处理器 |

## 为什么重要

推测执行的价值在于降低新观测进入闭环后的等待，不等于跳过真实反馈。

## 方法与核心原理

- **执行轴：** 用历史真实观测和已发动作构建条件；将预测反馈接到同一模型继续起草下个动作块。新观测到达时，比较同一缓存潜状态在草稿条件与真实条件下的去噪转移差异，而不只是对预测画面算像素误差。
- **去噪轴：** 外推整块动作的去噪候选，一批验证多步；继续模式从通过检查的最长前缀继续。直接动作复用模式可在视频检查后跳过动作检查，降低延迟但可能牺牲成功率。这里的“前缀”是去噪步，不是已执行的机器人动作前缀。
- 双卡实现让第二份模型在检查同时从真实反馈重新推理；若草稿通过就取消恢复。单卡配置则先检查，未通过才恢复。LingBot-VA、Next Forcing 用视频条件生成动作，OpenWAM-α 联合去噪；验证不得破坏原模型的依赖。

```mermaid
flowchart TD
  A["执行当前块并起草下个块"] --> B["真实反馈到达"]
  B --> C{"缓存转移是否通过检查"}
  C -->|是| D["复用动作或从验证前缀继续去噪"]
  C -->|否或未完成| E["按真实反馈恢复推理"]
  D --> F["交付下一块"]
  E --> F
```

## 评测对比与工程边界

- RoboTwin 2.0 未见指令双 GPU 对比：Next Forcing 版本 93.23%，平均 146.68 ms；Faster-WAM 为 92.52%、290.82 ms，但后者训练方案不同。对同为四步视频去噪和批量动作求解的单 GPU 参考，Next Forcing 328.08→157.85 ms，较能独立看出执行轴预算的效果（表 5）。
- 真机 §5.5：在 64 条纸箱示范微调的 OpenWAM-α 上，以 15 Hz 执行 8 步动作块，块间停住等待。六组成对试验的平均反馈到动作等待为 452.24→254.65 ms，约 1.78×；单卡恢复分支会先付出检查成本。该数值不等于端到端机器人节拍，也不是免微调即可完成新任务。
- 保存命中、拒绝、恢复延迟及 GPU 预算。改的是采样轨迹，不保证与原采样器逐样本等价。

## 结论

Spec-WAM 用到达的新观测决定预计算能否复用。

- 分别测草案通过率和回退延迟。
- 反馈到动作延迟不代替成功率。
- 不同模型与平台的加速结果不可互换。

## 工程实践

复验时分别记录块内验收、块间验收、回退、反馈到动作延迟和动作成功率。

## 局限

延迟收益受动作分块、观测偏移和回退频率影响，不等于模型在任意硬件上同倍加速。

## 关联

- [纵深路线](../../roadmap/depth-wam.md)

- [动作分块](../methods/action-chunking.md)：对照当前块的执行窗口、下一块的预计算，以及观测到达后的切换条件。
- [生成式世界模型](../methods/generative-world-models.md)
- [OpenWAM](paper-openwam.md)
- [Fast-WAM](paper-fast-wam.md)

## 参考来源与继续阅读

- [arXiv v1](https://arxiv.org/abs/2612.29141v1) · [来源核对](../../sources/papers/paper-spec-wam.md)
