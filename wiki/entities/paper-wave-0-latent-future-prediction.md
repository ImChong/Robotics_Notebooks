---
type: entity
tags: [paper, vla, world-action-models, latent-future-prediction, lightweight-world-model]
status: complete
updated: 2026-12-11
project_id: wave-0
arxiv: "2610.18568"
related:
  - ../methods/vla.md
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/wave-0_arxiv_2610_18568.md
sources:
  - ../../sources/papers/wave-0_arxiv_2610_18568.md
  - ../../sources/raw/wechat_senlanke_manipulation_33_papers_2026-10-12_16.md
summary: "WAVE-0（arXiv:2610.18568）：用 257M 参数的轻量潜在世界模型连接预训练 VLA 与世界动作模型，把 VLM 生成的潜在动作计划翻译为未来表征，避免完整视频生成的计算开销。"
---

# WAVE-0：用轻量潜在未来预测连接 VLA 与 WAM

**WAVE-0 在预训练 VLA 之上加一个小型潜在世界模型，让预测出的动作后果直接参与动作生成，而不生成完整视频。**

## 一句话定义

**用轻量级潜在未来预测（latent future prediction）连接短视距 VLA 策略与长视距视频/世界动作模型，在不产生高像素推理延迟的前提下注入前瞻状态表征。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| WAM | World Action Model | 世界动作模型 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

摘要指出，多数 WAM 依赖昂贵的视频生成；而纯潜在方法要么只把预测未来当辅助目标，要么需要大规模视频预训练才能从次优的视觉转移中推断潜在动作。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["Stage 1: Latent World Model 训练 (论文 §3.2)"]
        A1["当前图像 I_t / 未来图像 I_t+h"] --> A2["冻结 SigLIP encoder + visual projector, 空间池化得到 S_t / S_t+h"]
        A3["真值动作序列 A_t + 机器人状态 s_t"] --> A4["Action encoder 得到 Z_a; State encoder 得到 z_s"]
        A2 --> A5["World model: 带 action-conditioned AdaLN-Zero 的 Transformer, 预测潜在残差"]
        A4 --> A5
        A5 --> A6["预测未来表征 = S_t + 残差"]
        A6 --> A7["损失: 未来余弦距离 + 残差 SmoothL1 + 反事实动作排序 (错配动作作负样本)"]
    end
    subgraph S2["Stage 2: 未来条件策略微调"]
        B1["当前观测 + 语言指令 + 可学习 latent action queries"] --> B2["PaliGemma VLM planner (来自 pi0.5)"]
        B2 --> B3["线性投影得到 latent action plan"]
        B3 --> B4["冻结的 world model 预测未来视觉表征"]
        B4 --> B5["Resampler 池化为 12 个未来 conditioning tokens"]
        B5 --> B6["Action expert (flow matching): 与 VLM 上下文一起 attend, 去噪生成动作块"]
        B3 -.-> B8["对齐损失: 与 Stage 1 的 Z_a 对齐"]
    end
    A7 --> B4
    A4 -.-> B8
```

图依据：论文 §3.1-3.2（Latent World Model / Latent Action Planning / Future-Conditioned Action Generation）、§4.1 / Fig.2

## 核心信息

| 项目 | 内容 |
|------|------|
| arXiv | [2610.18568](https://arxiv.org/abs/2610.18568) |
| 作者 | Haomin Wang, Anqiong Ji, Ke Wang, Zhongshan Liu, Ru Ying, Ran Zheng, Zhipeng Zhang（arXiv 作者列表） |
| 机构 | 未核实（摘要页未列） |
| 开源状态 | **未核查代码**（摘要页未列代码链接） |

## 核心原理

- **底座：** 预训练 VLA，其 VLM 输出潜在动作计划。
- **轻量世界模型：** 257M 参数，把潜在动作计划翻译为预测的未来表征。
- **引导动作：** 预测的动作后果直接指导动作生成。

## 工程实践

### 源码运行时序图

对应官方仓库 [`AutoLab-SAI-SJTU/WAVE-0@eaeb492`](https://github.com/AutoLab-SAI-SJTU/WAVE-0/tree/eaeb492)（基于 LeRobot 框架组织 `src/lerobot/configs/train.py` 训练配置，以及 LIBERO/RoboTwin 评估脚本 `scripts/eval/libero/_internal/run_libero_worker.py`）。以下按核对的训练与 LIBERO 并行评估入口展示运行链：

```mermaid
sequenceDiagram
    autonumber
    actor SH as "scripts/eval/libero/eval_libero.sh"
    participant Train as "src/lerobot/configs/train.py"
    participant Worker as "scripts/eval/libero/_internal/run_libero_worker.py"
    participant Policy as "WAVE-0 策略 (lerobot.policies)"
    participant Env as "LiberoEnv"

    Note over Train,Policy: 训练阶段由 TrainPipelineConfig 加载数据集、视觉与潜在未来预测监督头
    SH->>Worker: 分片调度评估任务并加载预训练 PreTrainedConfig 策略
    Worker->>Env: 创建 LiberoEnv 仿真环境与预处理管线
    loop 回合内控制步 (lerobot_eval.eval_one)
        Env-->>Worker: 输出图像与关节状态观测
        Worker->>Policy: 预测未来潜在表征条件下的动作序列
        Policy-->>Env: 下发机器人执行动作并返回成功率统计
    end
```

## 评测与结果

以下数字来自 arXiv 摘要（论文 HTML 版未生成），本库未复现。

| 评测 | 论文报告成功率 |
|------|----------------|
| [RoboTwin 2.0](./robotwin.md) | 91.47% |
| [LIBERO](./libero-benchmark.md) | 98.7% |
| [LIBERO-Plus](./paper-rcl-2510-13626-libero-plus-in-depth-robustness-analysis-of-visi.md) / LIBERO-Pro / LIBERO-Para（分布偏移） | 88.0% / 61.4% / 75.0% |
| 真机任务 | 在 π0.5 上从 38.3% 提升到 73.3% |

摘要另指出世界模型直接用真实机器人动作、以反事实排序目标训练，不需要像素重建或大规模视频预训练。摘要未给出推理延迟。

## 与其他工作对比

| 路线 | 未来预测形式 | 与 WAVE-0 的差异 |
|------|--------------|------------------|
| [π0.5](./paper-pi05-open-world-vla.md)（真机底座） | 无显式未来预测 | WAVE-0 在其上加 257M 潜在世界模型，用预测后果条件化动作专家 |
| 视频生成式 WAM（见 [世界动作模型](../concepts/world-action-models.md)） | 生成未来视频帧 | 摘要称其计算昂贵；WAVE-0 只在潜在空间预测未来表征 |
| [FLARE](./paper-sa-2505-15659-flare-robot-learning-with-implicit-world-modelin.md) 等潜在未来辅助目标路线 | 预测未来潜表征作为辅助损失 | 摘要指出此类方法只把未来当辅助目标；WAVE-0 让预测直接输入动作生成 |
| [Motus](./paper-sa-2512-13030-motus-a-unified-latent-action-world-model.md) 等潜在动作路线 | 从视频转移推断潜在动作 | 往往需大规模视频预训练；WAVE-0 直接在机器人动作上训练世界模型 |

除 π0.5 真机提升为论文同协议对照外，其余均为路线层面的定性区分，不共享评测口径。

## 结论

**一句话总判：用小型潜在世界模型提供未来信息，是在保留 WAM 收益的同时压低计算成本的一条路线，但收益需要与完整视频 WAM 对照。**

1. **未来预测可以留在潜在空间** — 摘要以避免视频生成开销为主要动机。
2. **世界模型规模可以很小** — 257M 参数是论文给出的规模。
3. **与 VLA 底座的衔接是关键** — 潜在动作计划的质量决定预测信息的可用性。

## 局限与风险

- 成功率为论文自报；摘要未给出推理延迟，轻量化收益尚缺时间开销数据。
- 对 VLM 潜在动作计划的依赖，使误差可能在两级之间累积（推测）。

## 关联页面

- [VLA 方法总览](../methods/vla.md)
- [世界动作模型](../concepts/world-action-models.md)
- [生成式世界模型](../methods/generative-world-models.md)

## 参考来源

- [论文归档](../../sources/papers/wave-0_arxiv_2610_18568.md)
- [公众号综述摘录（33 篇 Manipulation）](../../sources/raw/wechat_senlanke_manipulation_33_papers_2026-10-12_16.md)
- [arXiv PDF](https://arxiv.org/pdf/2610.18568)：已通读方法部分（实验与附录以略读为准）：§3 方法（§3.1-3.2）、§4.1 实现细节；§4 实验、附录略读

## 推荐继续阅读

- [arXiv:2610.18568](https://arxiv.org/abs/2610.18568)
