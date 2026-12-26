---
type: entity
project_id: dreamer-v4-2509-24527
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-25
arxiv: "2509.24527"
project: https://danijar.com/dreamer4
venue: "arXiv 2025"
summary: "Dreamer4 在基于 shortcut forcing 的可扩展动作条件视频模型中离线训练策略，Minecraft 钻石任务为7/1000；世界模型真人交互结果14/16，机器人部分仅反事实生成。"
related:
  - ./paper-shenlan-wm-13-dreamerv3.md
  - ./paper-dreamer-latent-imagination.md
  - ./paper-sa-2010-02193-dreamerv2-mastering-atari-with-discrete-world-mo.md
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/dreamerv4_arxiv_2509_24527_v1.md
  - ../../sources/papers/sun_awesome_wm_2509_24527_dreamerv4-training-agents-inside-of-scal.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/dreamerv4_arxiv_2509_24527_v1.md
---

# Dreamer 4 · Training Agents Inside of Scalable World Models

## 一句话定义

把高容量、快速动作条件视频世界模型当作离线训练环境：在固定数据集上训练模型与任务头，再在想象中优化行为，不要求训练中的真实环境交互。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WM | World Model | 预测动作后果 |
| MBRL | Model-Based Reinforcement Learning | 模型内学习策略 |
| MTP | Multi-Token Prediction | 多步预测任务动作和奖励 |
| PMPO | Preference Matching Policy Optimization | 用优势符号区分反馈的策略目标 |
| GQA | Grouped Query Attention | 降低 KV cache 开销 |
| FVD | Fréchet Video Distance | 视频分布质量指标 |

## 为什么重要

相比过去 RSSM 低维状态，作者用交互式视频模型表达复杂对象交互，以贴合训练时不能频繁真实交互的应用。机器人方面目前只是视频生成示例，不能称已掌握真实接触力学或闭环控制。

## 流程总览

```mermaid
flowchart TD
    subgraph P1["Phase 1：世界模型预训练"]
        VID["视频帧"] --> TOKN["因果 Tokenizer<br/>MAE 掩码 + MSE/LPIPS 重建损失"]
        TOKN --> Z["连续表征 z（冻结）"]
        Z --> DYN["交互式动力学 Transformer<br/>与动作交错，shortcut forcing 训练（x-prediction）"]
        ACTS["动作（可选，无标签视频仅用学习嵌入）"] --> DYN
    end
    subgraph P2["Phase 2：智能体微调"]
        DYN --> AGT["插入 agent token（任务嵌入）<br/>策略头 + 奖励头，MTP 长度 L=8"]
    end
    subgraph P3["Phase 3：想象训练"]
        CTX["数据集上下文起点"] --> ROLL["世界模型自回归展开<br/>从 flow head 采样 z，从策略头采样 a"]
        AGT --> ROLL
        ROLL --> ANN["奖励头给奖励 r，价值头给 v"]
        ANN --> TD["TD-learning 训练价值头（λ-return）"]
        ANN --> PMPO["PMPO 优化策略头<br/>优势符号 + 行为先验 KL"]
    end
```

图依据：论文 §3 与 Algorithm 1（三阶段）、§3.1 Causal Tokenizer、§3.2 Interactive Dynamics、§3.3 Imagination Training、Fig.2。


## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Danijar Hafner、Wilson Yan、Timothy Lillicrap |
| 机构 | 谷歌 DeepMind（Google DeepMind） |
| 论文 | [arXiv:2509.24527v1](https://arxiv.org/abs/2509.24527v1)，2025 |
| 项目页 | [官方项目](https://danijar.com/dreamer4) |
| 策展 | 兼容 Awesome World Models 第236项，实际内容以作者原文为准 |

## 核心原理

1. 冻结 tokenizer 的连续表征，动作、signal level、step size 与图像 token 交错；shortcut forcing 将两个较小去噪步蒸馏进大步，预测 x-space clean latent（训练式7、ramp weight式8）缓解误差积累，推理每帧4步。
2. 空间和时间注意力分离，每4层一次时间注意力，GQA 减少 KV cache；2B 参数中 400M tokenizer+1.6B dynamics。
3. 训练时新增 task token，其他模态不反向注意 task token，以避免未来预测由任务泄漏；策略和奖励头用 MTP；最后冻结 transformer，以行为先验 KL 与 PMPO 优势符号训练 actor、lambda return 训练 value。
4. Minecraft 训练基于2541小时 contractor VPT 动作视频，23个键盘二元分量和121种鼠标类别；没有额外线上环境训练。评测通过人工规定的任务提示顺序执行多阶段复杂任务。

## 评测指标与实验基线对比

| 设定 | 作者结果及条件 |
|---|---|
| Minecraft 离线钻石 | 1000次、每次60分钟随机世界、空库存；钻石0.7%（7/1000）、铁镐29.0%；VLA Gemma3 铁镐11.2%、WM+BC 16.9%，均未获钻 |
| 人在模型内交互 | Dreamer4 14/16，Oasis large 5/16，Lucid 0/16；区别于上面的策略评测 |
| H100 视频推理 | 21 FPS，640×360，9.6秒上下文；完整训练使用256–1024 TPU-v5p |
| 动作数据 | 2541小时视频，仅100小时实际配对动作得到归一化PSNR 85%、SSIM100%；这里归一化以无动作和全动作版本为端点 |
| 真机相关数据 | SOAR 180小时，7D相对末端动作、256×256、5FPS；作者展示动作反事实预测，无新真机策略成功率 |

完整模型表2 FVD57，朴素 diffusion forcing baseline 306、0.8 FPS；推理速率不是机器人闭环 Hz，也不能把 16 倍采样步缩减直接理解成端到端提速。

## 工程实践

对于机器人任务，必须验证动作空间、接触预测、实际状态反馈和世界模型偏差；从固定数据训练的想象策略可能利用模型缺陷。作者页面未出现可运行 Dreamer4 官方源码/检查点链接；Open Dreamer 是另一个项目，不等于作者原版。本次未运行模型。

## 源码运行时序图

**不适用**：截至 2026-12-25 作者项目页未列可执行训练/推理仓库或检查点；上方流程为论文结构，不是已验证代码调用链。

## 局限与风险

钻石成功率只有0.7%，游戏的长时序是实际 60min 测试，不表示模型连续保持60min真实一致；上下文9.6s，库存偶有视觉漂移。真实机器人仅数据集生成，不能外推到任意本体动作与真机技能。大规模 TPU 训练条件不应与单 H100推理混淆。

## 结论

与 DreamerV1–V3 在线环境交互的模型内学习不同，V4 用固定离线数据与快捷去噪 Transformer，主要证明复杂游戏动作预测和离线想象训练的可能性。读者应优先比较真实策略成功率、动作条件准确性与模型滚动误差，而非只看生成 FPS。

## 关联页面

- [Dreamer V1](./paper-dreamer-latent-imagination.md) · [V2](./paper-sa-2010-02193-dreamerv2-mastering-atari-with-discrete-world-mo.md) · [V3](./paper-shenlan-wm-13-dreamerv3.md)
- [Generative World Models](../methods/generative-world-models.md)
- [Model-Based RL](../methods/model-based-rl.md)
- [Manipulation](../tasks/manipulation.md) · [Locomotion](../tasks/locomotion.md)
- [Awesome World Models](./awesome-world-models.md) · [技术地图](../overview/sun-awesome-wm-technology-map.md)

## 参考来源

- [论文及全部附录核对](../../sources/papers/dreamerv4_arxiv_2509_24527_v1.md)
- [原策展条目](../../sources/papers/sun_awesome_wm_2509_24527_dreamerv4-training-agents-inside-of-scal.md)
- [作者项目页](https://danijar.com/dreamer4)

## 推荐继续阅读

- [原始论文](https://arxiv.org/abs/2509.24527)
- [作者发布视频与说明](https://danijar.com/dreamer4)
