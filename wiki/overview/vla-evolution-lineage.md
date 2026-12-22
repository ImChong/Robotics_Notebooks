---
type: overview
tags: [vla, vision-language-action, survey, rt2, pi0, helix, gr00t, action-chunking, hierarchical-control, pinkrobot]
status: complete
updated: 2026-12-22
related:
  - ../methods/vla.md
  - ../comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md
  - ../comparisons/robot-foundation-model-company-paths-2026.md
  - ../overview/vla-wm-reading-roadmap-14-papers-technology-map.md
  - ../entities/paper-saycan.md
  - ../methods/robotics-transformer-rt-series.md
  - ../methods/action-chunking.md
  - ../methods/diffusion-policy.md
  - ../methods/pi07-policy.md
  - ../entities/paper-octo.md
  - ../entities/paper-rt-2.md
  - ../entities/paper-pi0.md
  - ../entities/paper-openvla.md
  - ../entities/isaac-gr00t.md
  - ../entities/gemini-robotics.md
  - ../entities/helix-25.md
  - ../entities/figure-ai.md
  - ../concepts/embodied-three-layer-control-architecture.md
  - ../concepts/foundation-policy.md
original:
  - ../../sources/papers/rt_1_arxiv_2212_06817.md
  - ../../sources/papers/rt2_vla_reading_arxiv_2307_15818.md
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
  - ../../sources/papers/pi0_arxiv_2410_24164.md
  - ../../sources/papers/pi05_reading_arxiv_2504_16054.md
  - ../../sources/papers/gr00t_n1_arxiv_2503_14734.md
  - ../../sources/papers/fast_action_tokenization_arxiv_2501_09747.md
  - ../../sources/blogs/figure_ai_helix_25_zero_shot_30_home_generalization.md
sources:
  - ../../sources/papers/rt_1_arxiv_2212_06817.md
  - ../../sources/papers/rt2_vla_reading_arxiv_2307_15818.md
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
  - ../../sources/papers/pi0_arxiv_2410_24164.md
  - ../../sources/papers/pi05_reading_arxiv_2504_16054.md
  - ../../sources/papers/gr00t_n1_arxiv_2503_14734.md
  - ../../sources/papers/fast_action_tokenization_arxiv_2501_09747.md
  - ../../sources/blogs/wechat_pinkrobot_vla_evolution_hierarchical_2026-09-17.md
  - ../../sources/blogs/figure_ai_helix_25_zero_shot_30_home_generalization.md
summary: "从动作表示、语义更新与控制执行三个角度比较 RT-1、RT-2、OpenVLA、π 系列、GR00T N1 和 Helix。"
---

# VLA 演进：从动作 Token 到分层具身智能体

> **本页定位**：为 [PinkRobot · VLA 演进综述](https://mp.weixin.qq.com/s/w2QP2RXmpA5juqUjyd0tsQ) 提供 **按问题线索组织的阅读坐标**；算法与实体细节以 [VLA 方法页](../methods/vla.md)、[RT-2](../entities/paper-rt-2.md)、[π₀](../entities/paper-pi0.md) 等专页为准。与 [Mimic 控制演进](./mimic-control-evolution-lineage.md)、[深度 RL Off/On-policy 演进](./deep-rl-off-on-policy-evolution.md) 同属 PinkRobot 系列纵览。

## 一句话定义

视觉语言动作模型（VLA）把图像和语言指令转换成机器人动作。模型可以逐项生成离散动作符号，也可以用独立动作模块一次生成一段连续轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉、语言与动作统一的多模态策略 |
| VLM | Vision-Language Model | 预训练视觉–语言语义主干 |
| OXE | Open X-Embodiment | 跨本体机器人数据与 RT-X 训练混合 |
| OFT | Optimized Fine-Tuning | OpenVLA 并行连续 chunk + 高效微调配方 |
| FAST | Efficient Action Tokenization | DCT + BPE 频域动作 tokenizer |
| RECAP | RL with Experience and Corrections via Advantage-conditioned Policies | π\*₀.₆ 经验驱动后训练框架 |
| WBC | Whole-Body Control | 全身低层协调与平衡控制 |

## 为什么重要

一次生成更多动作可以减少推理调用，但机器人执行这段动作期间，物体位置可能已经变化。比较动作表示时，要同时看动作何时开始执行、何时能采纳新观测。

## 核心机制

```mermaid
flowchart LR
  IN["图像与任务指令"] --> V["语义与视觉特征"]
  V --> D["离散动作符号，如 RT-2"]
  D --> A["解码到机器人动作空间"]
  V --> C["连续动作模块，如 π₀"]
  C --> A
  A --> L["按本体控制周期执行"]
  L -->|接收新观测| IN
```

| 迁移 | 核心问题 | 典型解法 |
|------|----------|----------|
| **① token 化** | 如何把机器人动作接入 LLM 训练栈 | 逐维 bin → 文本式动作 token（RT-2） |
| **② 连续化** | 量化误差、AR 延迟、多峰轨迹 | action chunk、Diffusion/Flow、专用 Action Expert |
| **③ 层级化** | 语义推理频率 vs 闭环控制频率 | System 2/1/0、异步 chunk、WBC/阻抗低层 |

## 四类 VLA 结构（可组合）

| 类型 | 语义 | 动作 | 代表 |
|------|------|------|------|
| 单体自回归 | 统一 Transformer | 离散 token 自回归 | RT-2、OpenVLA |
| VLM + Action Expert | 冻结/部分冻结 VLM | Flow/Diffusion chunk | π₀、CogACT、GR00T N1 |
| 分层双/三系统 | 较慢的语义更新 | 较快的视觉运动与全身控制 | Helix、Helix 02 |
| 轻量端侧 | 小 VLM、少视觉 token | 异步 flow chunk | SmolVLA、Gemini On-Device 2 |

## 主线时间线（分段检索）

| 阶段 | 代表 | 主要贡献 | 本库入口 |
|------|------|----------|----------|
| 技能规划 | SayCan | LLM × affordance 价值函数 | [SayCan](../entities/paper-saycan.md) |
| 统一序列 | Gato、VIMA | 动作即 token；多模态 Prompt | [统一多模态 token](../methods/unified-multimodal-tokens.md) |
| 机器人 Transformer | RT-1 | 大规模真机离散策略 | [RT 系列](../methods/robotics-transformer-rt-series.md) |
| VLA 成形 | RT-2 | Web 语义 co-fine-tune | [paper-rt-2](../entities/paper-rt-2.md) |
| 跨本体数据 | OXE / Octo | schema 统一 + 开源通用策略 | [Octo](../entities/paper-octo.md) |
| 开源 VLA | OpenVLA | 完整权重与微调路径 | [OpenVLA](../entities/paper-openvla.md) |
| 连续 VLA | π₀ | VLM + Flow Action Expert | [π₀](../entities/paper-pi0.md) |
| 动作 token 效率 | FAST、OFT | 频域 token / 并行 chunk | [action-chunking](../methods/action-chunking.md) |
| 人形工业 VLA | GR00T N1 | 视觉语言主干与动作生成模块 | [Isaac GR00T](../entities/isaac-gr00t.md) |
| 三系统全身 | Helix 02 | 语义、视觉运动与低层稳定 | [Gemini / Figure 对照](../entities/gemini-robotics.md) |
| Index 预训练 + 家庭零样本 | Helix 2.5 | 单基座 · 30 unseen homes · 56% vs 9% ablation | [Helix 2.5](../entities/helix-25.md) |
| 经验与记忆 | π\*₀.₆、MEM、RLT、π₀.7 | RECAP、多尺度记忆、steering | [π₀.₇](../methods/pi07-policy.md) |

## 动作表示机制选型

| 机制 | 适合 | 主要代价 |
|------|------|----------|
| 逐维离散 token | 中低频、复用 LLM 栈 | 量化 + AR 延迟 |
| FAST 频域 token | 仍要 AR 但提高序列效率 | tokenizer 与训练复杂度 |
| 连续并行 chunk（OFT/ACT） | 单峰或强反馈任务 | 多峰分布表达弱 |
| Diffusion / Flow | 灵巧、多峰、长 chunk | 积分/去噪步数 → 延迟 |
| RL 残差（RLT） | 精密局部在线适配 | 安全探索与稳定性 |

**读法：** 不存在唯一最优动作头；应同时看 **控制频率、动作维数、多峰程度、硬件延迟与后训练数据**。

## 多时间尺度：与学习栈的接口

| 时间尺度 | 触发依据（示例） | VLA 模块 | 类比经典栈 |
|----------|----------|----------|------------|
| 慢 | 任务与场景变化 | VLM / System 2 | 任务规划、行为树 |
| 中 | 观测更新与轨迹重规划 | Action Expert / System 1 | 视觉伺服、局部轨迹 |
| 快 | 本体控制周期 | System 0 / 低层策略 | WBC、阻抗、关节伺服 |

关键不是「VLA 替代 MPC/WBC」，而是 **接口定义**：VLA 输出 chunk 或全身参考，低层保证动力学可行与高频稳定。概念对齐见 [具身三层控制架构](../concepts/embodied-three-layer-control-architecture.md)。

## 现代 VLA 统一计算图（抽象）

```mermaid
flowchart TB
  pre["Web / video / language 预训练"]
  s2["Semantic VLM / System 2<br/>子任务 / 推理"]
  mem["Memory + Embodiment ID"]
  s1["Action Expert / System 1<br/>Diffusion / Flow / Chunk"]
  s0["Low-level / System 0<br/>WBC / impedance / RL prior"]
  robot["Robot + 传感反馈"]

  pre --> s2
  s2 --> mem --> s1 --> s0 --> robot
  robot -.-> s2
  robot -.-> s1
```

与 2023 RT-2 的最大区别：**VLM 不再直接「说出动作」**，而是作语义大脑；Action Expert 作运动皮层；System 0 作脊髓/反射层；记忆与 RL 闭合部署环。

## 数据与训练范式

数据源演进：**单机器人示范 → 多任务真机 → OXE + Web VLM → 人视频 / 仿真 / rollout / 纠正 / 在线 RL**。

训练目标从单一 BC 扩展为多损失混合（语义、子任务、动作、记忆、价值/优势等——权重因系统而异）。部署后 **RECAP、RLT、LWD** 等路线把失败与干预变为后训练信号。

## 开放问题

- **语义 vs 实时**：靠分层与语义特征缓存，而非无限放大 VLM 频率
- **互联网知识 vs 物理经验**：重量、摩擦、接触需机器人/仿真/在线数据补全
- **BC 上限 vs 自主提升**：安全探索、reward、off-policy 稳定、灾难性遗忘
- **跨本体**：缺「机器人版统一词表」；FAST schema、adapter、Motion Transfer 并行探索
- **长程任务**：显式具身记忆管理器，而非硬塞全历史进 context
- **安全与失效恢复**：碰撞约束、置信度、fallback；与 MPC/CBF/WBC/行为树长期共存

## 工程实践

固定输入相机、本体、任务和计算设备，记录图像采集、推理结束、首个动作执行、新观测首次影响动作四个时刻。对照长短动作块时，同时报告中途截断次数和完整任务成功率。

## 局限

Figure 的 56% 与 9% 是 Helix 2.5 官方 30 户测试中有无 Index 预训练的对照。它不能用来排列不同机器人的动作表示方式。各家的系统编号也没有统一的频率定义。

## 关联页面

- **方法总览：** [VLA](../methods/vla.md)
- **五类模型 taxonomy：** [VLM/VLN/VLA/VLX/WM](../comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md)
- **公司路线对照：** [机器人基础模型与通用人形：公司技术路线对照](../comparisons/robot-foundation-model-company-paths-2026.md) — 将本页的动作架构演进映射到不同团队的公开研究重点，不把公司分类当作性能排名。
- **14 篇精读地图：** [vla-wm-reading-roadmap](./vla-wm-reading-roadmap-14-papers-technology-map.md)
- **Foundation policy 抽象：** [foundation-policy](../concepts/foundation-policy.md)

## 推荐继续阅读

- [RT-2 项目页](https://robotics-transformer2.github.io/)
- [Physical Intelligence · π₀](https://www.pi.website/blog/pi0)
- [Figure · Helix 02](https://www.figure.ai/news/helix-02)
- [Figure · Helix 2.5](https://www.figure.ai/news/helix-2-5-zero-shot-30-home-generalization)
- [Open X-Embodiment](https://robotics-transformer-x.github.io/)

## 参考来源

公众号提供选题线索。下列一手材料有独立通读记录，按各自版本核对机制和实验。

[RT-1](../../sources/papers/rt_1_arxiv_2212_06817.md) · [RT-2](../../sources/papers/rt2_vla_reading_arxiv_2307_15818.md) · [OpenVLA](../../sources/papers/openvla_reading_arxiv_2406_09246.md) · [π₀](../../sources/papers/pi0_arxiv_2410_24164.md) · [π₀.₅](../../sources/papers/pi05_reading_arxiv_2504_16054.md) · [GR00T N1](../../sources/papers/gr00t_n1_arxiv_2503_14734.md) · [FAST](../../sources/papers/fast_action_tokenization_arxiv_2501_09747.md) · [Figure 官方 Helix 2.5 评测](../../sources/blogs/figure_ai_helix_25_zero_shot_30_home_generalization.md)

- [PinkRobot · VLA 演进：从动作 Token 到分层具身智能体](../../sources/blogs/wechat_pinkrobot_vla_evolution_hierarchical_2026-09-17.md)
