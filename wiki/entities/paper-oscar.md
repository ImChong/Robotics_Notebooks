---

type: entity
tags:
  - world-models
  - video-generation
  - manipulation
  - cross-embodiment
  - policy-evaluation
  - cosmos
  - skeleton-conditioning
  - nvidia
status: complete
updated: 2026-12-08
arxiv: "2606.04463"
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../methods/generative-world-models.md
  - ../concepts/video-as-simulation.md
  - ../methods/roboarena.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../overview/world-models-route-03-virtual-sandbox.md
  - ./cosmos-3.md
  - ./paper-shenlan-wm-15-worldgym.md
  - ./paper-kairos-native-world-model-stack.md
  - ./paper-driftworld.md
  - ./current-robotics-currentworld.md
  - ./paper-masked-visual-actions.md
  - ./paper-wall-ss.md
  - ../tasks/manipulation.md
  - ../concepts/mano.md
sources:
  - ../../sources/papers/oscar_arxiv_2606_04463.md
  - ../../sources/repos/oscar_public.md
  - ../../sources/sites/oscar-project-page.md
original:
  - ../../sources/papers/oscar_arxiv_2606_04463.md
summary: "OSCAR：以 2D 运动学骨架作跨具身动作条件，四阶段数据管线筛得 18 万集，单 GH200 微调 Cosmos-Predict2.5-2B；开环视频质量超越 14B Kinema4D，RoboArena 虚拟策略评测与真机排名强相关。"
---

# OSCAR（跨具身动作条件世界模型）

**OSCAR**（*OSCAR: Omni-Embodiment Action-Conditioned World Model for Robotics*，arXiv:2606.04463v2，2026，[项目页](https://wuzy2115.github.io/oscar-project-page/)，[代码](https://github.com/wuzy2115/oscar-public)）由 **Zhuoyuan Wu**（北京大学）与 **Jun Gao**（密歇根大学 / NVIDIA）提出：面向 **机器人策略评估** 的 **精确动作条件视频世界模型**，在 **跨具身泛化** 与 **开环生成质量** 上同时推进，并以 **RoboArena** 真机排行榜验证虚拟评测可用性。

## 一句话定义

**一个 2B 级动作条件视频世界模型：用无纹理 2D 骨架统一机器人臂与人类手条件，经大规模策展–过滤–去重数据管线联合训练，在单卡 GH200 上微调 Cosmos-Predict2.5，使虚拟 rollout 上的策略成功率与真机评测强相关。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 预测未来观测/状态以支撑评估或规划 |
| DiT | Diffusion Transformer | 扩散去噪 Transformer 骨干（本文基于 Cosmos-Predict2.5-2B） |
| FK | Forward Kinematics | 由关节角计算各连杆 SE(3) 位姿 |
| URDF | Unified Robot Description Format | 机器人运动学链与几何描述格式 |
| MANO | hand Model with Articulated and Non-rigid defOrmations | 参数化人手模型，用于人类 egocentric 数据骨架投影 |
| MMRV | Mean Maximum Rank Violation | 策略排名与真机的一致性指标（越低越好） |
| VAE | Variational Autoencoder | 视频潜空间编解码器（本文使用 WAN 2.1 VAE） |
| CFG | Classifier-Free Guidance | 无分类器引导（训练以 0.2 概率丢弃骨架条件，推理 `w=6`） |

## 为什么重要

- **策略评估代理：** 将 WM 从「会生成未来视频」推进到「**虚拟成功率能预测真机排名**」——在 RoboArena 七策略上报告 Spearman **ρ +0.750**、Pearson **r +0.852**、MMRV **0.571**，对齐 [Video-as-Simulation](../concepts/video-as-simulation.md) 与 [虚拟沙盒路线](../overview/world-models-route-03-virtual-sandbox.md) 的核心诉求。
- **跨具身条件设计：** **2D 骨架线框** 只编码运动学树，不绑定机器人纹理；同一表示可覆盖 Franka、KUKA、AgiBot G1、HSR 与 **MANO 人手**，人类 egocentric 数据经 warm-start 混合可提升开环指标（PSNR **24.24** vs robot-only **23.48**）。
- **数据工程即方法：** 从 **216 万** 公开源集经四阶段管线降至 **18 万** 高质量集——说明 WM 上限常受 **场景多样性 + 去重** 约束，而非仅堆模型参数；2B 模型即可超越 **14B Kinema4D** 开环指标。
- **训练成本友好：** **单 GH200** 完成 Cosmos-Predict2.5-2B 微调，FPS **2.214**（同卡），降低动作条件 WM 复现门槛。

## 核心原理

| 模块 | 作用 |
|------|------|
| **基座** | [Cosmos-Predict2.5-2B](./cosmos-3.md) — rectified-flow **DiT** + **WAN 2.1 VAE**；首帧 RGB 锚定外观 |
| **动作条件** | URDF/MANO **FK → 2D 骨架栅格化** → VAE 编码 → 与噪声视频 latent **patch 级相加** |
| **数据管线** | 策展 → 质量过滤 → SigLIP+轨迹语义去重 → Qwen3-VL-30B-A3B-Instruct 字幕 |
| **训练** | Stage 1：15k iter 四具身机器人；Stage 2：机器人+人类 **warm-start** 混合 |
| **策略评估** | 给定首帧+动作序列自回归 rollout → **GPT-5** 判成功/配对偏好 → 与 [RoboArena](../methods/roboarena.md) 真机排名对照 |

### 数学形式与条件注入

- **Rectified-Flow 基座与首帧锚定（§3.1）：** WAN 2.1 VAE 将视频编码为时空潜变量 $z_0$，DiT 预测速度场 $v_\theta(z_t, t, c)$ 拟合 $(\epsilon - z_0)$，其中 $z_t = (1 - t)z_0 + t\epsilon$；在图像条件生成中，每步去噪都将首个时间位置潜变量覆写为首帧 $I_0$ 的干净 VAE 编码，模型仅对后续帧去噪。
- **2D 运动学骨架投影（§3.2）：** 对 URDF 运动学树 $(V(M), E(M))$ 与关节角 $q_t$，经前向运动学得各连杆位姿 $\{T_{k,t}\}_{k=1}^K = \mathrm{FK}(q_t, M)$，取连杆原点 $o_k$ 按相机内参 $K_{\text{cam}}$ 与外参 $T_{\text{world}}^{\text{cam}}$ 透视投影至像素坐标 $(u_{k,t}, v_{k,t}) = \pi(K_{\text{cam}}, T_{\text{world}}^{\text{cam}} T_{k,t} o_k)$，在黑底画布上栅格化边连线、关节点圆点及夹爪状态指示 $S_t$。
- **人手统一扩展与逐 Token 相加：** 对人类第一视角数据，仅把运动学三元组 $(M, q_t, o_k)$ 替换为 **MANO** 参数化人手模型即可共用同一栅格化接口。骨架序列 $S_{1:T}$ 经同一 WAN 2.1 VAE 编码为与目标视频同形的 $z^s$，再分别通过独立 patch embedder $PE_v$ 与 $PE_s$ 映射后**逐 token 相加**送入 DiT（对比论文附录 A.4 中将 80 步 14-D 末端增量压为全局 `adaLN` 向量的 latent-action 基线，空间对齐更精确）。

### 数据管线总览

```mermaid
flowchart LR
  subgraph sources [公开源 ~216 万集]
    R[机器人\nDROID / RH20T / InternData\nAgiBot / AIROA-MoMa]
    H[人类 egocentric\nEgoDex / EPIC-Kitchens]
  end
  subgraph pipeline [四阶段管线]
    C[① 策展\n5 机器人 + 2 人类集]
    F[② 过滤\n长度 / 静态相机 / 有效动作 / 骨架可见]
    D[③ 去重\nSigLIP 视觉聚类 + 轨迹 RMS]
    Cap[④ 字幕\nQwen3-VL-30B]
  end
  subgraph out [训练集]
    T[180,657 集\n机器人 94,830 + 人类 85,827]
  end
  R --> C
  H --> C
  C --> F --> D --> Cap --> T
```

### 条件注入（方法）

```mermaid
flowchart TB
  I0[首帧 RGB I₀\n外观锚定] --> VAEv[VAE 编码]
  SK[骨架序列 S₁:ₜ\nFK + 投影 + 栅格化] --> VAEs[VAE 编码]
  VAEv --> PEv[patch embed]
  VAEs --> PEs[patch embed]
  Z[噪声视频 latent zₜ] --> PEv2[patch embed]
  PEv --> SUM[逐 token 相加]
  PEs --> SUM
  PEv2 --> SUM
  SUM --> DiT[Cosmos DiT 去噪]
  DiT --> DEC[VAE 解码 → 未来视频]
```

## 开环生成（论文 Table 2，四具身均值）

在自建 200 条评测集（按 $\sqrt{N}$ 配额抽自 6 个子集：AgiBot G1 `75`、AIROA-MoMa `23`、DROID `29`、InternData `30`、RH20T-cfg5 `23`、RH20T-cfg7 `21`，按 Kinema4D 协议取前 49 帧、同卡 GH200 计时）上的平均结果：

| 方法 | 参数量级 | PSNR↑ | SSIM↑ | LPIPS↓ | FVD↓ | FPS↑ |
|------|----------|------:|------:|-------:|-----:|-----:|
| Kinema4D | **14B** | 17.68 | 0.741 | 0.198 | 17.07 | 0.089 |
| Genie Envisioner | 2B | 23.29 | 0.838 | 0.140 | 15.37 | 1.382 |
| EnerVerse-AC | ~1.5B | 20.47 | 0.746 | 0.223 | 33.70 | 1.900 |
| **OSCAR** | **2B** | **24.24** | **0.846** | **0.094** | **7.08** | **2.214** |

### 消融实验（论文 Table 3）

| 消融组 | 变体 | PSNR↑ | SSIM↑ | LPIPS↓ | FVD↓ | FID↓ |
|--------|------|------:|------:|-------:|-----:|-----:|
| 条件表示（纯机器人） | Latent action | 19.22 | 0.784 | 0.170 | 12.03 | 26.11 |
| 条件表示（纯机器人） | Mesh rendering | 23.11 | 0.831 | 0.106 | 7.89 | 16.38 |
| 条件表示（纯机器人） | **Skeleton** | **23.48** | **0.832** | **0.106** | **7.69** | **16.37** |
| 数据配方（Skeleton） | +Human 从头混训 | 23.87 | 0.842 | 0.097 | 7.65 | 15.72 |
| 数据配方（Skeleton） | **+Human warm-start** | **24.24** | **0.846** | **0.094** | **7.08** | **15.07** |

## RoboArena 策略评测（65 session × 7 策略）

| 条件表示 | MMRV↓ | Spearman ρ↑ | Pearson r↑ | SISR_Δ (pp)↓ |
|----------|------:|------------:|-----------:|-------------:|
| Latent action | 1.429 | +0.643 | **+0.867** | 1.98 |
| Mesh rendering | 0.714 | +0.679 | +0.781 | 3.04 |
| **Skeleton（OSCAR）** | **0.571** | **+0.750** | +0.852 | **1.73** |

评测对象：π₀-flow、π₀-FAST、PG-flow、PG-FSQ、PG-FAST、PG-FAST+、PG-Bin 等 **DROID 通用策略**（共 455 个 `(session, policy)` 单元、1,365 对配对比较）；相机内参用 **MoGe-v2**、外参用 **CtRNet-X**（BPnP）估计后人工筛选 65 个对齐良好的 session；每个 rollout 均匀采样 32 帧（`512×288`）交 **GPT-5**（`gpt-5-2025-08-07`，high reasoning effort）输出二值成功与配对偏好。在 100 条真实夹（50 成功/50 失败）校准中，GPT-5 与人类标签一致率为 78/100（specificity **0.90**、recall **0.66**、Pearson $r=0.58$），偏向保守判负而不虚高。

## 源码运行时序图

入口：推理 `bash scripts/run_inference.sh agibot_465`（底层调用 `torchrun --nproc_per_node=1 inference/inference_oscar.py`）或调用 `OSCARDiffusersPipeline` / `OSCARDiffSynthPipeline`；CPU 骨架渲染示例 `python demo/render_skeleton.py`。

```mermaid
sequenceDiagram
  autonumber
  participant Demo as demo/render_skeleton.py
  participant Sh as scripts/run_inference.sh
  participant CLI as inference/inference_oscar.py
  participant Loader as worldsim model_loader.py
  participant Core as inference/_core.py
  participant Model as CosmosI2VControlModel
  participant DiT as MinimalV1LVGDiT

  opt 独立 CPU 骨架渲染示例
    Demo->>Demo: 读取 episode_meta.npz 经 yourdfpy FK 与投影输出 skeleton.mp4
  end
  Sh->>CLI: 提取首帧 PNG 与 caption 后 torchrun 启动 main
  CLI->>Loader: load_model_from_checkpoint 加载 cosmos2_robot_plus_human_v2_70f
  Loader-->>CLI: 返回加载 DCP 分片后的 CosmosI2VControlModel
  CLI->>Core: load_first_frame_np 与 load_video_np 读取首帧和骨架视频
  CLI->>Core: 调用 run_inference 传入视频帧、条件帧与 prompt
  Core->>Model: prepare_batch_skeleton 并在线计算 Cosmos-Reason1-7B 文本嵌入
  Core->>Model: get_data_and_condition 经 Wan2pt1 VAE 编码首帧与骨架条件
  Model->>DiT: generate_samples_from_batch 构造 CFG velocity_fn
  loop num_steps 步 FlowUniPC 去噪采样
    DiT->>DiT: forward 拼接条件掩码与骨架 latent 经 additional_x_embedder 融合
    DiT-->>Model: sample_scheduler.step 迭代更新 latents
  end
  Model-->>Core: model.decode 通过 Wan2pt1 VAE 解码视频张量
  Core-->>CLI: 返回张量并由 save_img_or_video 写入 outputs 下 MP4 文件
```

图依据：`wuzy2115/oscar-public@4dea2f6`（2026-12-07 核对），通读 `README.md`、`demo/README.md`、`demo/render_skeleton.py`、`scripts/run_inference.sh`、`inference/inference_oscar.py`、`inference/_core.py`、`oscar_diffusers/pipeline.py`、`oscar_diffsynth/pipeline.py` 与 `worldsim/_src/` 相关模型/配置代码（该公开仓为推理与骨架渲染示例发布，不含训练入口）；未下载 `OSCAR-2B` 权重或运行 GPU 推理。

## 工程实践

| 工程项 | 论文 / 官方实现口径 |
|--------|---------------------|
| **开源边界（部分开源）** | [`wuzy2115/oscar-public`](https://github.com/wuzy2115/oscar-public)（Apache-2.0）提供推理 CLI、`oscar_diffusers`/`oscar_diffsynth` 封装、CPU 骨架渲染示例及 14 组评测案例配置；HF 发布 `zywu2115/OSCAR-2B`（~5 GB DCP 分片 + ~500 MB assets）、`OSCAR_robot`、`OSCAR_human` 与 `OSCAR_policy_rollout`；公开仓**不含训练脚本**（`v2_with_human_70f.py` 仅保留折叠后的推理配置） |
| **微调超参（A.3）** | 单张 **GH200** 两阶段微调：AdamW `lr=3e-5`、`batch_size=16`、logit-normal 时间步采样（`shift=5`）；多源频率回火权重 $w_i \propto n_{\text{frames},i}^{1/3}$（$T=3$）；81 帧窗口起始帧按开合信号中点穿越的梯形先验偏向抓取/释放时刻；CFG 以 `0.2` 概率置零 $S_{1:T}$ |
| **数据清洗策略（§4, A.1）** | RH20T 仅保留 `cfg5`/`cfg7`（剔除缺本体状态的 `cfg1` 与外参偏差大的 `cfg3`）；4 项过滤要求 `≥70` 帧、静态相机、非平凡动作、骨架可见；SigLIP 余弦 `>0.95` 视觉聚类 + 64 步轨迹 RMS 去重；`Qwen3-VL-30B-A3B-Instruct`（vLLM，15 fps / DROID 1–2 fps）生成 80–100 词英文 caption |
| **推理与硬件要求** | 推荐 `≥24 GB` 显存 GPU（CUDA 12.4+，无 TransformerEngine 时回退 PyTorch SDPA）；默认 `480×640`、81 帧、`num_steps=35`（FlowUniPC）、`guidance=6.0`、`shift=5.0`，在线调用 `nvidia/Cosmos-Reason1-7B` 编码提示词；注意 `Wan2.1` VAE 首块时间感受野跨前 16 帧，全帧平铺首帧与真值前 16 帧在定量复现时略有差异（CLI 提供 `--rgb-video` 对齐基准） |

## 结论

**策略评估代理的关键是「虚拟排名能否预测真机」，骨架条件与策展数据比堆参数更管用。**

1. **开环 2B 可超 14B** — 四具身均值 PSNR/SSIM/LPIPS/FVD **24.24 / 0.846 / 0.094 / 7.08**，相对 Kinema4D（14B）全面更好，且同卡 FPS **2.214** vs 0.089。
2. **骨架条件赢在跨具身与评估** — 无纹理 2D 骨架覆盖 Franka/KUKA/AgiBot/HSR 与 MANO 人手；RoboArena 上 skeleton MMRV **0.571**、Spearman **ρ +0.750**、Pearson **r +0.852**，整体排名与误差（$\text{SISR}_\Delta$ **1.73 pp**）优于 latent action 与 mesh。
3. **人类数据 warm-start 有开环收益** — robot+human PSNR **24.24** vs robot-only **23.48**；mesh 难混人手数据。
4. **数据工程即方法** — 公开约 **216 万** 集经滤除与去重至 **180,657**（机器人 94,830 + 人类 85,827）；重复场景易诱导 freeze-frame。
5. **虚拟相关 ≠ 取消真机** — 仍有 $\text{SISR}_\Delta$ **1.73 pp** 与 VLM 保守偏置（recall 0.66）；适合加速迭代与预筛选，不能替代 RoboArena 分布式真机验证。
6. **训练门槛友好** — 单 GH200 微调 Cosmos-Predict2.5-2B；首帧 RGB 锚定外观，骨架经 FK→栅格化→VAE 与噪声 latent 逐 token 相加。

## 与相邻工作的分界（对比）

| 对比轴 | OSCAR | Kinema4D / Genie Envisioner | IRASim / Ctrl-World（latent-action） | [WorldGym](./paper-shenlan-wm-15-worldgym.md) |
|--------|-------|----------------------------|--------------------------------------|-----------------------------------------------|
| **条件形式** | **2D 骨架**（跨具身） | pointmap / gripper 渲染 | 压缩 latent 动作嵌入 | 动作条件 + VLM 奖励 |
| **规模** | **2B**，单 GH200 | 14B / 多卡 | 各异 | — |
| **评估侧重** | **RoboArena 排名相关性** | 开环视频指标为主 | IRASim 亦报相关性 | MC + VLM 奖励靶场 |
| **人类数据** | **EgoDex + EPIC** warm-start | 以机器人为主 | 有限 | — |

## 局限与风险

- **标定与运动学质量瓶颈（§6）：** 可用训练数据规模受制于原始数据集相机内外参与关节标注精度——标定误差会直接导致骨架与 RGB 画面错位（如 RH20T-cfg3 被整批剔除）。
- **静态相机假设（§4.2）：** 数据过滤剔除了相机明显移动的片段，当前版本无法直接建模主动视角变化或移动底盘长程漫游中的视角切换。
- **2B 骨干容量与 OOD 退化（§6, 附录 A.9）：** 2B 参数规模虽降低了训练开销，但在未见场景（如 Ego4D 户外/小场景 OOD 探测）中像素保真度明显下降，扩至更大骨干仍需更多算力。
- **VLM 裁判保守偏置与非实时推理（§5.4, 附录 A.10.3）：** GPT-5 裁判在真实夹校准中 recall 为 **0.66**（specificity **0.90**），对部分完成度容易漏判成功；推理速度为 **2.214 FPS**（同卡），适合离线批量评估而非高频实时控制搜索。
- **上游数据与模型许可限制（附录 Table 12）：** 仓库代码采用 Apache-2.0，但 InternData-A1 / AgiBot / AIROA-MoMa（CC-BY-NC-SA 4.0）、EgoDex（CC-BY-NC-ND 4.0）、EPIC-Kitchens（CC-BY-NC 4.0）以及 MANO / HaMeR 均含非商用或研究用途限制。
- **常见误区 1（骨架条件 = 低精度）：** 消融显示 mesh 与 skeleton 开环指标接近，但 mesh 绑定 URDF 资产、难混入人手数据；策略评估上骨架 MMRV 最优。
- **常见误区 2（虚拟相关 = 可完全替代真机）：** Spearman **ρ +0.750** / Pearson **r +0.852** 表明强相关，但仍存在 **$\text{SISR}_\Delta$ 1.73 pp** 差距；仅用于加速预筛选而非取消 [RoboArena](../methods/roboarena.md) 真机验证。
- **常见误区 3（数据越多越好）：** 公开 **216 万** 集经滤除与去重后仅 **18 万** 有效训练集；重复场景会诱导 **freeze-frame** 退化解。

## 关联页面

- [Generative World Models](../methods/generative-world-models.md) — 动作条件视频 WM 谱系
- [robot-world-models-training-loop-taxonomy](../overview/robot-world-models-training-loop-taxonomy.md) — 学习型模拟器 / 视频 WM 三线坐标
- [world-models-route-03-virtual-sandbox](../overview/world-models-route-03-virtual-sandbox.md) — 虚拟沙盒策略评估路线
- [RoboArena](../methods/roboarena.md) — 分布式真机评测框架
- [Cosmos 3](./cosmos-3.md) — 基座视频扩散平台
- [WorldGym](./paper-shenlan-wm-15-worldgym.md) — 同类 WM 策略评估靶场
- [DriftWorld](./paper-driftworld.md) — 1-step drifting：强调推理时搜索速度
- [CurrentWorld-0](./current-robotics-currentworld.md) — **不统一**低层动作空间的跨本体对照（产业博客；确认未开源）
- [Masked Visual Actions](./paper-masked-visual-actions.md) — 像素掩码条件：前向/逆向统一 + 策略评估
- [Manipulation](../tasks/manipulation.md) — 操纵策略与评测语境
- [MANO（参数化人手网格模型）](../concepts/mano.md) — 本文扩展人类第一视角数据所采用的统一手部骨架/网格接口
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页兼跨其 ② 世界模型与 ④ 校准层：视频世界模型作虚拟策略评估器，RoboArena 评测与真机排名强相关
- [WALL-SS](./paper-wall-ss.md) — next-scale AR 虚实成功率校准对照（训练代码待发布）

## 参考来源

- [OSCAR 论文归档（arXiv:2606.04463）](../../sources/papers/oscar_arxiv_2606_04463.md)
- [wuzy2115/oscar-public 代码索引](../../sources/repos/oscar_public.md)
- [OSCAR 项目页归档](../../sources/sites/oscar-project-page.md)

## 推荐继续阅读

- [arXiv 摘要与 PDF](https://arxiv.org/abs/2606.04463)
- [项目页](https://wuzy2115.github.io/oscar-project-page/)
- [GitHub — oscar-public](https://github.com/wuzy2115/oscar-public)
- [RoboArena 论文](https://arxiv.org/abs/2506.18123) — 真机评测协议背景
