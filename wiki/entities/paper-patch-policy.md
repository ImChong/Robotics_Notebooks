---
type: entity
tags: [paper, robot-learning, vision-transformer, dense-representation, vla, imitation-learning]
status: complete
updated: 2026-12-10
arxiv: "2607.18236"
summary: "Patch Policy 直接使用预训练 ViT 的密集 patch token，以块因果注意力实现轻量高频控制；相对全局池化提升 40%，参数约为 OpenVLA-OFT 的 0.7%。"
original: ../../sources/papers/patch_policy_arxiv_2607_18236.md
sources:
  - ../../sources/papers/patch_policy_arxiv_2607_18236.md
  - ../../sources/sites/patch-policy-github-io.md
related:
  - ../methods/vla.md
  - ../concepts/vision-transformer.md
  - ../tasks/manipulation.md
---

# Patch Policy：密集视觉表征的轻量高频控制

**Patch Policy** 是一种不依赖大型 VLM、直接把预训练 ViT 密集 patch 特征接入机器人策略 transformer 的轻量架构。

## 一句话定义

**Patch Policy：密集视觉表征的轻量高频控制**：Patch Policy 直接使用预训练 ViT 的密集 patch token，以块因果注意力实现轻量高频控制；相对全局池化提升 40%，参数约为 OpenVLA-OFT 的 0.7%。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ViT | Vision Transformer | 输出图像 patch token 的视觉骨干 |
| VLM | Vision-Language Model | 大型视觉语言模型 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| OFT | OpenVLA Optimized Fine-Tuning | 论文中的大型策略对照 |

## 为什么重要

- **研究与工程定位：** Patch Policy 直接使用预训练 ViT 的密集 patch token，以块因果注意力实现轻量高频控制；相对全局池化提升 40%，参数约为 OpenVLA-OFT 的 0.7%。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 流程总览

```mermaid
flowchart LR
  OBS["多视角图像观测 o_t"] --> VIT["预训练 ViT 编码器 (冻结)<br/>取全部 patch 特征 P×D"]
  GOAL["目标: 图像经同一编码器<br/>或目标向量 g 拼接到每个 token"] --> CAT["拼接得到 T×P×(...) 输入张量"]
  VIT --> CTX["滚动上下文窗口 T 帧"]
  CTX --> CAT
  CAT --> FLAT["展平为 T×P 序列<br/>+ 可学习 1D 位置编码"]
  FLAT --> TR["Transformer 策略<br/>block-causal mask: 帧内双向, 帧间因果"]
  TR --> HEAD["动作头 (VQ-BeT 或 Diffusion Policy)<br/>在每帧最后一个 patch token 输出动作块"]
  HEAD --> ACT["执行动作 (receding horizon)"]
  ACT -. "新观测" .-> OBS
```

图依据：论文 §2.1 Observation Trunk、§2.2 Policy Learning / Fig. 2。

## 核心机制

全局池化把每帧压成单 token，会抹去操作所需的局部空间结构；完整 VLA 又带来较大参数量和推理延迟。Patch Policy 以 block-causal attention 允许同一时刻的 patch 相互注意，同时阻止未来观测泄漏，保留标准策略的时间因果性。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与工程价值

- 四个仿真、三个真实环境套件上，相对先进全局池化表征取得 **40% 相对提升**。
- 相对微调 OpenVLA-OFT 高 **18%**，参数量约为其 **0.7%**。
- 适合将冻结视觉骨干与小策略头部署到需要高频反应的控制端，并作为大型 VLA 的低延迟替代基线。

## 结论

**Patch Policy 的主张是：机器人策略缺的不是更大的模型，而是被全局池化抹掉的局部空间结构——把预训练 ViT 的密集 patch token 原样接进策略 transformer，用约 0.7% 的参数量就能压过微调后的大型 VLA。**

- 真正起作用的是 **不做全局池化**：每帧压成单 token 会丢掉操作所需的局部空间结构，保留密集 patch 带来相对先进全局池化表征的 **40% 相对提升**。
- **block-causal attention** 是让这件事成立的必要设计：同一时刻的 patch 可以互相注意，同时阻止未来观测泄漏，保住标准策略的时间因果性。
- 定位是 **高频反应式控制**：冻结视觉骨干 + 小策略头，相对微调 OpenVLA-OFT 高 18%、参数量约为其 0.7%，可作大型 VLA 的低延迟替代基线；代价是放弃了经大型 VLM 编码所附带的语言对齐能力。
- 主要未决项是延迟–精度曲线：不同 ViT、相机数量与真实控制频率下的表现尚需核对，声称的高频优势不能默认在所有配置下成立。
- 开源状态：截至 2026-07-22，[项目页](https://patch-policy.github.io/) 的 GitHub 入口仍为 “coming soon”，复现须等代码释出。

## 与其他工作对比

| 维度 | Patch Policy | 全局池化表征策略 | 大型 VLA（OpenVLA-OFT 等） |
|------|--------------|------------------|----------------------------|
| 视觉接口 | 直接消费预训练 ViT 的密集 patch token | 每帧压成单 token，抹去局部空间结构 | 经大型 VLM 编码，附带语言对齐 |
| 参数规模 | 冻结骨干 + 小策略头，参数远小于大型 VLA | 轻量 | 大，推理延迟高 |
| 时间因果 | block-causal mask：帧内密集注意 + 阻止未来泄漏 | 视实现而定 | 视实现而定 |
| 控制频率 | 面向高频反应式控制 | 中 | 受参数量与延迟预算约束 |
| 相对表现 | 较先进全局池化与微调 OpenVLA-OFT 均有提升（见「实验与工程价值」） | 作为被超越基线 | 精度可观但难满足高频预算 |

## 局限与开源状态

- 尚需核对不同 ViT、相机数量与真实控制频率下的延迟–精度曲线。
- **源码运行时序图：不适用。** 截至 2026-07-22，[项目页](https://patch-policy.github.io/) 的 GitHub 入口仍为 “coming soon”。

## 关联页面

- [VLA](../methods/vla.md)
- [Vision Transformer](../concepts/vision-transformer.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

- [论文归档](../../sources/papers/patch_policy_arxiv_2607_18236.md)
- [项目页归档](../../sources/sites/patch-policy-github-io.md)
- [arXiv PDF](https://arxiv.org/pdf/2607.18236)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 Patch Policy（2.1 Observation Trunk、2.2 Policy Learning）、§3.1–3.3 实验设置与基线

## 推荐继续阅读

- [Patch Policy 项目页](https://patch-policy.github.io/)
- [论文 PDF](https://arxiv.org/pdf/2607.18236)
