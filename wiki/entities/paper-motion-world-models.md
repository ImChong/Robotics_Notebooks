---
type: entity
project_id: motion-world-models
arxiv: "2612.41448"
project: https://lostxine.github.io/MWMs/
code: https://github.com/LostXine/MWMs
weights: https://huggingface.co/variante/MWMs-CALVIN
status: complete
updated: 2026-12-27
tags: [paper, robotics, generative-world-models, imitation-learning]
summary: "用单一视频骨干平铺预测未来 RGB、稠密像素运动和相对深度，利用内部特征直接一次前向解码机器人动作块。"
original:
  - ../../sources/papers/motion-world-models-arxiv-2612-41448.md
sources:
  - ../../sources/papers/motion-world-models-arxiv-2612-41448.md
  - ../../sources/sites/motion-world-models.md
  - ../../sources/repos/motion-world-models.md
  - ../../sources/models/motion-world-models-calvin.md
related:
  - ../methods/generative-world-models.md
  - ../methods/imitation-learning.md
  - ../concepts/world-action-models.md
  - ./paper-wamology.md
---

# MWMs：面向机器人控制的运动世界模型 / Motion World Models for Robot Control

## 一句话定义

让预训练视频扩散模型联合学习 RGB、光流和相对深度的未来变化，再把其内部表征与当前本体感知和任务指令结合，直接输出动作块，而不在控制时生成视频。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| MWM | Motion World Model | 对未来外观、运动及几何共同建模 |
| DiT | Diffusion Transformer | 预训练扩散 Transformer，作为未来特征提取骨干 |
| LoRA | Low-Rank Adaptation | 低秩参数适配，不改基础模型权重 |
| RAFT | Recurrent All-Pairs Field Transforms | 估算训练数据两帧间光流 |
| EMA | Exponential Moving Average | 平滑策略头与 LoRA 权重的历史指数平均 |

## 为什么重要

视频 RGB 预测可能擅长外观却不能表达动作的几何约束；单独增加运动/深度分支会增参数和计算成本。利用预训练 RGB 视频骨干共享模态图像网格可以在不增加独立预测分支的条件下从更有结构的监督学习控制表征，同时避免部署时迭代生成视频的时间成本。

## 核心信息

| 维度 | 信息 |
| --- | --- |
| 机构 | 石溪大学（Stony Brook University） |
| 作者 | Xiang Li、Yichi Zhang、Kanchana Ranasinghe、Ryan Burgert、Michael S. Ryoo |
| 版本 | [arXiv:2612.41448v1](https://arxiv.org/abs/2612.41448v1)，2026-12-24 |
| 开放范围 | MIT 源码、CALVIN 三 checkpoint；依赖 Wan2.2-TI2V-5B；真机代码、权重、专用数据未核实公开 |

## 核心原理与流程总览

```mermaid
flowchart TD
    A["多视角示范 RGB 与文本"] --> B["首帧 RGB 网格条件"]
    A --> C["RAFT 光流与相对深度监督"]
    C --> E["未来三模态视图平铺"]
    B --> D["共享 Wan VAE 和 DiT"]
    E --> D
    D --> F["阶段一 Motion Dreamer LoRA"]
    F --> G["阶段二单次内部特征"]
    H["指令和本体状态"] --> I["Action Expert 离散动作分类"]
    G --> I
    J["示范动作监督"] --> I
    I --> K["执行动作子块后重新观测"]
    I -->|"动作监督联合更新 LoRA"| F
```

### 训练如何统一运动、深度与动作

- 每张 RGB、光流 HSV（方向、逐帧归一化幅值）、逐帧归一化相对深度都为三通道图像，camera×modality 固定不重叠拼接；首帧只填 RGB，其余为零，未来帧填监督数据，不用推理端真实光流/深度。未占用相机槽不计损失。
- 阶段一 Wan2.2-TI2V-5B 的 VAE、视频骨干基座和文本编码器冻结，训练 DiT LoRA 预测未来模态。CALVIN stage1 使用 ABC 中全部视频（未标注用通用 prompt），17 帧窗、rank32、64k 步、全局 batch192。
- 阶段二从 DiT 第 29 块取一次前向内部特征，联合优化 LoRA 与 Action Expert，用示范动作交叉熵监督，**不继续视频去噪损失**；输出每动作维 256 bins 后选最大值的 bin center。Plus 在 32 rank 之上扩展到 64，四频带 Fourier 状态编码、随机未来噪声，以及两份随机平移观测的对称 KL 一致性。实际运行 20k optimizer steps，但 Plus cosine schedule 配 40k；三种子均值和最佳 checkpoint 区分。

### CALVIN 部署接口（附录 B、源码）

| 组件 | 输入输出 |
| --- | --- |
| 图像 | 当前静态、腕部 RGB 各 128×128；2×3 视图拼接为 256×384 网格 |
| 文本/状态 | T5 指令特征和 15D robot state |
| Motion Dreamer | 首帧 VAE latent 1 帧＋未来 4 latent 噪声帧，timestep=1000 单次 DiT 第 29 块；特征 5×96×3072，经 MLP 投影 |
| Action Expert | 6 层、宽 768、12 heads；文本、视觉特征、本体状态与 17 个动作 query；输出 17×7×256 logits，归一化动作 bin center 后夹爪二值化 |
| CALVIN 闭环 | 动作块预测 17 步先执行 12 步，下次从新图像与状态规划；每子任务重置队列。没有解码未来视频或多次动作扩散 |

## 评测与对比

### CALVIN ABC→D 及受控消融

原文表 1 的 1,000 个 5 任务链，MWMs **4.625**、MWMs-Plus **4.743** 平均完成长度（最佳单独 checkpoint）；Plus 完成五个连续任务为 88.5%，不是固定独立任务成功率。相同 Plus checkpoint 在作者 RTX A5000 重跑 action hash 一致，RTX 5090 为 4.721；报告 907/1000 链结果完全匹配，不能跨平台宣称位元级一致。模型依然依赖基础视频预训练，没有额外机器人/人类视频阶段数据是 CALVIN 本地训练说明，而非整体训练数据量结论。

| 表 2 / 3 / S16（各三种子，最低验证 MSE 或固定 step） | 平均链长度 |
| --- | --- |
| RGB-only world model 联合 LoRA | 4.353 ± 0.124 |
| RGB-only 加 padding tokens 对齐输入长度 | 4.403 ± 0.070 |
| RGB+motion+depth，只有头训练 | 3.517 ± 0.106 |
| RGB+motion+depth，头与 LoRA 联合训练 | 4.528 ± 0.113 |
| 同特征，L1 / diffusion / 256-bin 离散分类 | 3.705 / 4.199 / 4.528 |
| MWMs-Plus step16k 三种子 | 4.692 ± 0.059 |

长度扫参见表 S14：Plus 执行 6/12/17 步分别 4.429/4.743/4.680，8–17 步保持较强；不能把减少执行步等同于成功率提升。附录 S10/S11 中额外视频损失、状态未来预测、历史图像/动作与因果 mask 也没有稳定改善基线。作者设计选择通过人工监督 Agent-assisted search 与完整预算复核，最优 checkpoint 不代表全部候选。

### 真机动作接口与指标

| 真机平台 | 训练示范和动作接口 |
| --- | --- |
| 单臂 xArm7 | 固定 D435+腕 D405 RGB，14D pose/joint/gripper state；15 Hz 7D base-frame TCP 速度及夹爪，装水果、排水果分别有 8,770、6,751 剪辑示范 |
| 双臂 Galaxea A1X | 固定 ZED2+双腕 D405 RGB，14D 关节/夹爪绝对目标，15 Hz 输出经底层控制插值到 200 Hz；376 episodes → 397 clips（374 训练） |

采集为 SAM 3 等辅助 scripted trajectories，不是模型无示范零样本；深度只参与采集与评分，learned policy 未读取深度。每任务每模型各 10 个试验。

| 指标 | RGB WM | MWM | π0.5 |
| --- | --- | --- | --- |
| 装水果首错停止，成功件数 / 50 | 17 | 33 | 未报告 |
| 装水果整串 5 件成功 | 0/10 | 4/10 | 未报告 |
| 排水果 2cm 内数 / 50 | 28 | 32 | 29 |
| 排水果平均误差 | 5.19 cm | 4.74 cm | 3.87 cm |
| 排水果整串达标 | 0/10 | 0/10 | 2/10 |
| 双臂锅放左炉（4cm/2.5cm 高度阈值） | 0/10 | 3/10 | 1/10 |

MWM 优于 RGB WM，但 π0.5 在排水果平均误差和完整达标率上反而更优，不能总结为所有指标超过其他 VLA。真实多任务泛化尚未得到测试。DROID 与 CALVIN 的独立预测评测中 RGB+M+D 4步 denoise 的 DreamSim 小于 RGB-only 16步（CALVIN 0.076 vs 0.088，DROID 0.130 vs 0.152）；不是运行中预测未来的必要步骤；PSNR 衡量归一化光流/相对深度图像，不等于米制深度、三维轨迹精度或物理轨迹可执行性。

### 推理时间与内存

论文 Table 4 的 RTX 5090 合成输入，3 次 warmup、2×30 plans 测量：Plus 缓存 T5 97.0 ms/plan、10.85 GiB；实时编码 136.5 ms/plan、21.43 GiB。按执行 12 动作摊销 8.1/11.4 ms/action，并非每个执行周期有新视觉决策（重规划仍需 97/136.5 ms 加环境/通信开销）。项目页另以 MWMs 报告 eager 与 CUDA graph，参数、条件与原文 Plus 表分开阅读；详见[官网归档](../../sources/sites/motion-world-models.md)。

## 结论

**核心增益在多模态监督塑造的视频特征及联合动作适配，而非部署端解码更逼真的未来视频。**

1. 比较骨干/感知监督时对齐输入 token 数、动作头和训练规模（表 2 的 padded-features 控制）。
2. 在每个固定 checkpoint 单独扫执行 horizon、记录实际重规划时延与耗时分布，不用 ms/action 摊销值代替闭环控制周期。
3. RGB-only 视觉输入不代表没有本体状态、文本或离线深度监督；部署迁移要校验动作坐标、夹爪与归一化。
4. 先复现发布的 CALVIN 权重与 legacy normalization，确认 1,000 条评测链和分种子，再探索公开范围外的真机训练。
5. 分开报告最佳 checkpoint、三种子均值、真机分母和预测图质量，避免将高预测相似度解释成闭环安全证明。

## 工程实践与开源状态

[官方 MIT 仓库](https://github.com/LostXine/MWMs) 与 [CALVIN 权重](https://huggingface.co/variante/MWMs-CALVIN) 已核对。三个 adapter/策略包约 161/523/846 MB，仍需 Wan2.2-TI2V-5B base，当前 CALVIN 每 shard 约 11–12GB VRAM；消费级 8GB GPU 不能根据 adapter 大小直接判断可运行。官方 `05_evaluate_policy.sh` 要求 CALVIN repo、模型、文本 cache，发布权重需 `--legacy_calvin_normalization`（历史 BF16 后缩放，与新默认不同）。未运行 GPU 权重或机器人。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant S as 05_evaluate_policy.sh
    participant E as mwm.policy.evaluate
    participant A as PolicyAgent
    participant B as WanFeatures
    participant H as ActionHead
    participant C as CALVIN env
    S->>E: Start per GPU evaluation shards
    E->>A: Load policy and text contexts
    E->>A: Reset subtask action queue
    loop Closed-loop execution
        E->>A: step with observation and instruction
        opt Queue empty
            A->>B: Encode tiled RGB and one DiT pass
            B-->>A: Last block features
            A->>H: predict features context and state
            H-->>A: 17 by 7 bin-centre actions
            A->>A: Enqueue first 12 actions
        end
        A-->>E: Pop one action and binarize gripper
        E->>C: env.step action
        C-->>E: New observation and info
    end
    E-->>S: Shard records
    S->>E: Aggregate if all shards succeeded
    E-->>S: summary.json
```

对应 `scripts/calvin/05_evaluate_policy.sh`，`mwm/policy/evaluate.py`，`PolicyAgent.plan/step/_predict`、`WanFeatures.encode/forward`、`ActionHead.predict`；[固定提交源码归档](../../sources/repos/motion-world-models.md) 保留入口。没有真机部署通用 wrapper 的可运行证明。

## 局限与风险

相对深度及每帧归一化光流不是度量三维场景流；未显式求接触力或动力学约束。真机仅两硬件、三项分任务训练，每策略十试验，双臂成功率仍低；真实任务数据、策略权重及 SDK 未核实公开。模型依赖 Wan 底座与高显存，图布局/prediction horizon 在不同相机布置和本体上需适配，不能直接外推视觉质量与动作表现的关联。

## 关联页面

- [Generative World Models](../methods/generative-world-models.md)
- [Imitation Learning](../methods/imitation-learning.md)
- [World Action Models](../concepts/world-action-models.md)
- [WAMology](./paper-wamology.md)：区分视频训练目标、动作读取未来特征与推理时解码的作用。
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [论文 v1 与附录核对](../../sources/papers/motion-world-models-arxiv-2612-41448.md)
- [项目主页归档](../../sources/sites/motion-world-models.md)
- [官方源码归档](../../sources/repos/motion-world-models.md)
- [CALVIN 模型卡归档](../../sources/models/motion-world-models-calvin.md)

## 推荐继续阅读

- [论文 §4 与附录 B–D](https://arxiv.org/html/2612.41448v1)：多模态受控消融、动作块执行长度、种子/平台复验。
- [官方代码](https://github.com/LostXine/MWMs)：先查看 `docs/calvin.md` 与 `docs/evaluation_integrity.md`。
