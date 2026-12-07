---
type: entity
tags:
  - paper
  - world-models
  - world-action-models
  - depth
  - optical-flow
  - manipulation
  - alibaba
  - open-source
  - china-embodied-opensource
status: complete
updated: 2026-12-07
arxiv: "2607.06559"
related:
  - ../overview/wm-action-consequence-category-03-geometry-4d.md
  - ../overview/world-model-physics-fidelity-outputs.md
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../overview/robot-world-models-action-consequence-technology-map.md
  - ../entities/paper-meco-wam-4d-geometry-cotraining.md
  - ../entities/paper-embodiedgen-v2-sim-ready-world-engine.md
  - ../entities/paper-rynnbrain-1-1.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md
  - ../../sources/blogs/wechat_embodied_ai_lab_world_model_physics_fidelity.md
  - ../../sources/papers/rynnbrain_1_1_arxiv_2607_17977.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/rynnworld-4d.md
summary: "RynnWorld-4D（arXiv:2607.06559）：统一扩散同步生成 RGB、深度、光流；Rynn4D 2.544 亿帧；RynnWorld-4D-Policy 单次前向读 4D latent 出动作，真机双手任务大幅领先所报基线（Hand-over 28.57% vs π₀ 2.86%，原文口径）。"
---

# RynnWorld-4D（4D Embodied World Models · arXiv:2607.06559）

**RynnWorld-4D**（*RynnWorld-4D: 4D Embodied World Models for Robotic Manipulation*，[arXiv:2607.06559](https://arxiv.org/abs/2607.06559)，阿里巴巴 DAMO Academy + 港中大等，[项目页](https://alibaba-damo-academy.github.io/RynnWorld-4D.github.io)）主张 **RGB + Depth + Flow（RGB-DF）** 同步演化才是 **物理 grounded 4D 表征**：在 **单一扩散过程** 中 co-generate 未来 RGB、深度图与光流；**RynnWorld-4D-Policy** 逆动力学头 **单次前向** 读取内部 4D latent 输出动作，绕过多步视频去噪，服务 **~9 Hz 闭环** 双手灵巧操作。

## 一句话定义

**2D 像素不够——用 RGB-DF 三联同步预测把外观、几何与跨帧运动绑在一起，Policy 头一次前向把 4D 想象翻译成控制。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RGB-DF | RGB, Depth, Flow | 外观–深度–光流 **投影 4D 表征** |
| DiT | Diffusion Transformer | 三分支 + **Joint Cross-Modal Attention** |
| 3D RoPE | 3D Rotary Position Embedding | **帧级** 几何–运动一致位置编码 |
| IDM | Inverse Dynamics Model | RynnWorld-4D-Policy **流匹配动作头** |
| CFM | Conditional Flow Matching | Policy ODE **4 步** 采样 |
| Rynn4D | — | **2.544 亿帧** 伪标注 depth/flow 混合数据集 |
| FPV | First-Person View | RealSense D435i 真机评测视角 |

## 为什么重要

- **代表策展「几何层」显式 4D 生成：** 深度补 **结构**、光流补 **运动**；可 back-project 为 **3D scene flow**，比纯 RGB 更接近 **6-DoF 末端动作空间**。
- **Policy 部署成本：** 骨干 **$N{=}1$ 前向** 抽 4D latent + 轻量 head **4-step ODE** → 有效 **~9 Hz** chunk 控制（$K{=}10$ actions @ 50 Hz 执行），对比 **逐步视频去噪 IDM** 路线。
- **真机 dexterous bimanual 大幅领先所报基线（原文口径）：** Hand-over（动态手间传递）**28.57%** vs $\pi_0$ **2.86%** / $\pi_{0.5}$ **0%**——显式 ** kinetic + geometric cue** 缓解 **高 DoF 自遮挡**。指标以原文报告的任务/硬件设定为准，非跨库统一榜单。
- **与 [MECo-WAM](./paper-meco-wam-4d-geometry-cotraining.md) 形成光谱：** Rynn **推理期保留 4D 生成**；MECo **训练加 4D、部署轻量**。

## 核心结构与方法

| 模块 | 方法要点 |
|------|----------|
| **输入** | 单帧 **RGB-D** + 语言指令 $l$ |
| **Tri-branch DiT** | RGB / Depth / Flow **独立 transformer** + **共享 cross-attention K/V**；同一 denoising loop **同步去噪** |
| **Joint Cross-Modal Attention** | 强制三分支 **外观–几何–运动一致** |
| **Frame-wise 3D RoPE** | 时空位置编码对齐 **几何与运动演化** |
| **Rynn4DDataset 1.0** | EpicKitchens/EgoVid + RoboMind/RDT/Galaxea 等；**伪 depth + flow** 伪标签 pipeline |
| **RynnWorld-4D-Policy** | 冻结 RynnWorld-4D；**Flow Former** 压缩 spatiotemporal tokens → CFM 动作头；chunk $K{=}10$，54-DoF（WUJI HAND） |

### RGB-DF 统一扩散 + Policy 单次前向

```mermaid
flowchart TB
  IN[RGB-D 单帧 + 语言]
  subgraph rw4d [RynnWorld-4D 统一扩散]
    BR[RGB 分支]
    BD[Depth 分支]
    BF[Flow 分支]
    XATTN[Joint Cross-Modal Attention]
    ROPE[Frame-wise 3D RoPE]
  end
  LAT[4D predictive latents\nN=1 前向]
  subgraph pol [RynnWorld-4D-Policy]
    FF[Flow Former]
    CFM[CFM 动作头 4-step ODE]
  end
  ACT[10-step action chunk]
  ROB[TIANJI M6 + WUJI HAND\n~9 Hz 重规划]
  IN --> rw4d
  BR & BD & BF --> XATTN --> ROPE --> LAT
  LAT --> FF --> CFM --> ACT --> ROB
```

### 六任务真机成功率（%，35 trials，论文 Table 5 摘要）

| Method | Dual Picking | Block Push | Hand-over | Bimanual Lift | Lid Place | Bowl Stack |
|--------|-------------|------------|-----------|---------------|-----------|------------|
| $\pi_0$ | 88.57 | 94.29 | 2.86 | 91.43 | 34.29 | 51.43 |
| $\pi_{0.5}$ | 94.29 | 100.00 | 0.00 | 94.29 | 37.14 | 42.86 |
| **RynnWorld-4D-Policy** | **94.29** | **97.14** | **28.57** | **97.14** | **65.71** | **65.71** |

## 源码运行时序图

入口：世界模型训练 `bash scripts/rynnworld4d-stage1.sh`（及 `stage2`/`stage3` 调用 `finetune_rynnworld4d.py`）；世界模型推理 `python inference-sft.py --model_path ./pretrained/Wan2.2-TI2V-5B-Diffusers --checkpoint_path <ckpt>`；策略训练 `bash scripts/rynnworld4d-policy.sh`（调用 `rynnworld4d_policy/train.py`）；策略真机服务 `cd rynnworld4d_policy && python serve_rynnworld4d_policy.py --port 8099 --checkpoint <policy_ckpt>`。

```mermaid
sequenceDiagram
  autonumber
  participant FT as finetune_rynnworld4d.py
  participant TR as RynnWorld4DTrainer
  participant DS as RynnWorld4DDataset
  participant INF as inference-sft.py
  participant PT as rynnworld4d_policy/train.py
  participant VP as VPP_Policy 与 WanFeatureExtractor
  participant FM as FlowMatchingPolicy
  participant SV as serve_rynnworld4d_policy.py

  FT->>TR: parse_args 后调用 get_model_cls 并执行 trainer.fit
  TR->>DS: prepare_dataset 加载预编码 RGB 与 depth/flow 潜变量
  loop 三阶段世界模型训练
    TR->>TR: compute_loss 注入共享噪声并运行三分支 DiT 前向与 MSE 反传
  end
  INF->>INF: load_sft_checkpoint 载入权重并在 RynnWorld4DInferencePipeline 多步去噪
  INF-->>INF: VAE 解码并通过 export_to_video 输出 rgb.mp4、depth.mp4 与 flow.mp4
  PT->>VP: hydra 实例化 VPP_Policy 并冻结加载 WanFeatureExtractor
  loop 策略训练循环
    PT->>VP: 喂入 TianjiVideoDataset 样本并提取单步 4D 块特征经 Video_Former 压缩
    VP->>FM: 传入条件特征与关节本体状态计算 FlowMatchingPolicy.loss
  end
  SV->>VP: 接收 OpenPI WebSocket 图像与状态并调用 eval_forward 单步提特征
  VP->>FM: sample 执行 4 步 Euler ODE 采样生成动作块并反归一化返回
```

图依据：`alibaba-damo-academy/RynnWorld-4D@2c74853`（2026-12-07 核对），通读了 `README.md`、`scripts/rynnworld4d-stage1.sh`、`scripts/rynnworld4d-stage3.sh`、`scripts/rynnworld4d-policy.sh`、`finetune_rynnworld4d.py`、`core/finetune/models/wan_i2v/rynnworld4d_trainer.py`、`inference-sft.py`、`rynnworld4d_policy/README.md`、`rynnworld4d_policy/train.py`、`rynnworld4d_policy/serve_rynnworld4d_policy.py`、`rynnworld4d_policy/policy_models/vpp_policy.py`、`rynnworld4d_policy/policy_models/module/wan_feature_extractor.py` 与 `rynnworld4d_policy/policy_models/edm_diffusion/flow_matching.py`；未下载预训练权重或运行训练、推理与真机服务。

## 实验要点

| 轴 | 报告口径（以论文为准） |
|----|------------------------|
| **Rynn4DDataset 1.0** | **254.4M+** 帧（depth/flow 伪标注） |
| **真机 SR（35 trials / 120s limit）** | 六任务见上表；Lid/Bowl **+8.57pp** vs 次优 DP |
| **w/o RynnWorld-4D latent** | ResNet-18 替代：Dual Picking **94.29→71.43%** |
| **模态消融** | 全 RGB-DF **优于** 任一子集（Depth 利空间精度，Flow 利运动敏感任务） |
| **控制频率** | 推理 ~1.1s / chunk；执行 50 Hz；**~9 Hz** 重查询 |
| **机构** | 阿里 DAMO、港中大、Hupan Lab 等 |

## 结论

**RynnWorld-4D 的赌注是「几何与运动必须与外观同步生成」，但真正让它能上机的是 Policy 只读一次 4D latent——把生成保真与控制频率解耦。**

- 起作用的机制是 **三分支 DiT 共享 cross-attention + frame-wise 3D RoPE**；模态消融显示全 RGB-DF 优于任一子集（Depth 管空间精度、Flow 管运动敏感），去掉 4D latent 换 ResNet-18 后 Dual Picking 从 94.29 掉到 71.43%。
- 增益集中在 **高 DoF 自遮挡** 任务：Hand-over 28.57% vs $\pi_0$ 2.86% / $\pi_{0.5}$ 0%，而 Dual Picking、Block Push 这类基线已近饱和的任务几乎拉不开差距——这是补短板而非全面超越。
- 部署上 **$N{=}1$ 前向 + 4 步 ODE**（~1.1 s/chunk，~9 Hz 重规划）是相对「多步 denoise 再 IDM」路线的核心工程取舍：不必在线解码完整视频也能控制。
- 主要局限：单 FPV RGB-D 遮挡敏感；254.4M 帧依赖 **伪 depth/flow 标注**，不能当真值；长 horizon 的 4D 一致性与动作忠实度尚未验证；算力门槛高。
- 与 [MECo-WAM](./paper-meco-wam-4d-geometry-cotraining.md) 构成同一问题的两端：本页 **推理期保留 4D 生成**，后者 **训练加 4D、部署零几何**；指标口径以原文报告的任务与硬件为准，非跨库统一榜单。

## 与其他工作对比

| 工作 | 关系 |
|------|------|
| **[MECo-WAM](./paper-meco-wam-4d-geometry-cotraining.md)** | **训练期 4D 专家、部署零几何**；Rynn **显式 4D 生成 + Policy 读 latent** |
| **Cosmos / Wan 2D WM** | 缺 **显式 depth/flow**；易 depth ambiguity |
| **NeRF / 3DGS / 4D Gaussians** | 场景特定或需 **多视角**；Rynn 保持 **单帧 RGB-D 条件 + 视频扩散可扩展性** |
| **UniPi / Motus IDM** | **多步 denoise 再 IDM**；Rynn **单次 4D 前向** |
| **[EmbodiedGen V2](./paper-embodiedgen-v2-sim-ready-world-engine.md)** | **环境层 sim-ready**；Rynn 偏 **像素–几何–运动预测层** |

## 常见误区或局限

- **误区：** 认为必须 **在线生成完整 RGB-DF 视频** 才能控制；Policy 路径 **只读一次 latent**，非逐步解码全视频。
- **误区：** pseudo depth/flow **等于真值**；大规模依赖 **伪标注**，sim 指标与真机 gap 仍存。
- **局限：** 单 FPV RGB-D **遮挡敏感**；254M 帧训练 **算力门槛高**；长 horizon **4D 一致性与动作忠实度** 待验证；与 WAM **联合 action 生成** 未在本作统一。

## 与其他页面的关系

- [wm-action-consequence-category-03-geometry-4d](../overview/wm-action-consequence-category-03-geometry-4d.md) — 显式 4D 生成代表
- [世界模型物理保真度输出轴](../overview/world-model-physics-fidelity-outputs.md) — 「几何/运动信号」族
- [动作后果技术地图](../overview/robot-world-models-action-consequence-technology-map.md) — 像素/几何/环境三层索引
- [World Action Models](../concepts/world-action-models.md) — Policy 头与 WAM 交界
- [MECo-WAM](./paper-meco-wam-4d-geometry-cotraining.md) — 推理高效几何 WAM 对照
- [Deform360](./paper-deform360-deformable-visuotactile-dataset.md) — 可变形体 3D 粒子对照数据
- [RynnBrain 1.1](./paper-rynnbrain-1-1.md) — 同达摩院 Rynn* 线的具身基础模型 / VLA 脑

## 推荐继续阅读

- [RynnWorld-4D 论文（arXiv:2607.06559）](https://arxiv.org/abs/2607.06559)
- [RynnWorld-4D 项目页](https://alibaba-damo-academy.github.io/RynnWorld-4D.github.io)
- [MECo-WAM 论文实体](./paper-meco-wam-4d-geometry-cotraining.md)
- [Generative World Models](../methods/generative-world-models.md) — Wan 系视频先验
- [RynnBrain 1.1 论文实体](./paper-rynnbrain-1-1.md)

## 关联页面

- [π₀ 策略](../methods/pi0-policy.md)：对照论文报告的策略基线。

## 参考来源

- [具身智能研究室 · 世界模型动作后果专题导读（2026-07）](../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md)
- [具身智能研究室 · 世界模型物理保真度导读（2026-07-27）](../../sources/blogs/wechat_embodied_ai_lab_world_model_physics_fidelity.md)
- [RynnWorld-4D 论文（arXiv:2607.06559）](https://arxiv.org/abs/2607.06559)
- [RynnBrain 1.1 论文摘录（arXiv:2607.17977）](../../sources/papers/rynnbrain_1_1_arxiv_2607_17977.md)
- [RynnWorld-4D 源码归档](../../sources/repos/rynnworld-4d.md)（<https://github.com/alibaba-damo-academy/RynnWorld-4D>）
- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
