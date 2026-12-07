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
  - cuhk
  - open-source
  - china-embodied-opensource
status: complete
updated: 2026-12-07
arxiv: "2607.06559"
project: "https://alibaba-damo-academy.github.io/RynnWorld-4D.github.io"
code: "https://github.com/alibaba-damo-academy/RynnWorld-4D"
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
  - ../../sources/papers/rynnworld_4d_arxiv_2607_06559.md
  - ../../sources/repos/rynnworld-4d.md
  - ../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md
  - ../../sources/blogs/wechat_embodied_ai_lab_world_model_physics_fidelity.md
  - ../../sources/papers/rynnbrain_1_1_arxiv_2607_17977.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
original:
  - ../../sources/papers/rynnworld_4d_arxiv_2607_06559.md
  - ../../sources/repos/rynnworld-4d.md
summary: "RynnWorld-4D（arXiv:2607.06559）：基于 Wan2.2-TI2V-5B 扩展三分支 DiT 同步生成 RGB、深度与光流（RGB-DF）；Rynn4DDataset 1.0 达 2.544 亿帧；RynnWorld-4D-Policy 单次前向读第 15 层 4D 潜特征经 Flow Former 与 4 步 ODE 出动作（~9 Hz 等效闭环），真机双臂灵巧手 6 任务领先所报基线（Hand-over 28.57% vs π₀ 2.86%，原文口径）。"
---

# RynnWorld-4D（4D Embodied World Models · arXiv:2607.06559）

**RynnWorld-4D**（*RynnWorld-4D: 4D Embodied World Models for Robotic Manipulation*，[arXiv:2607.06559](https://arxiv.org/abs/2607.06559) v2，阿里巴巴达摩院 DAMO Academy、香港中文大学 CUHK、湖畔实验室 Hupan Lab 等，[项目页](https://alibaba-damo-academy.github.io/RynnWorld-4D.github.io)）主张 **RGB + Depth + Optical Flow（RGB-DF）** 同步演化才是 **物理 grounded 的投影 4D 表征**：在 **单一流匹配扩散过程** 中同步生成未来 RGB、深度图与光流（可反投影为度量 3D 场景流）；**RynnWorld-4D-Policy** 则冻结世界模型，在 $t{=}500$ **单次前向** 抽取三分支第 15 层潜特征输入 Flow Former 与 4 步 Euler ODE 动作头，绕过多步视频去噪，服务 **~9 Hz 等效闭环** 的 54-DoF 双手灵巧操作。

## 一句话定义

**2D 像素视频缺乏显式几何与跨帧运动——用 RGB-DF 三联同步扩散把外观、深度与光流绑在一起，Policy 头通过单次前向读取内部 4D 潜特征直接映射为控制动作。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RGB-DF | RGB, Depth, and Optical Flow | 外观–深度–光流同步预测的 **投影 4D 表征** |
| DiT | Diffusion Transformer | 本文基于 Wan2.2-TI2V-5B 扩展的 30 层三分支去噪骨干 |
| JA | Joint Cross-Modal Attention | 每 3 层插入的跨分支跨模态注意力对齐模块（共 10 个） |
| 3D RoPE | 3D Rotary Position Embedding | JA 中配合帧内掩码保持像素级几何–运动对齐的位置编码 |
| IDM | Inverse Dynamics Model | 逆动力学模型；RynnWorld-4D-Policy 采用单次前向潜特征抽取取代完整去噪后 IDM |
| CFM | Conditional Flow Matching | 世界模型与 Policy 动作头（4 步 Euler ODE）共用的流匹配目标 |
| AEPE | Average End-Point Error | 将色轮光流视频反解码为二维位移向量后评估的平均端点误差 |
| FPV | First-Person View | 真机 RealSense D435i 头戴第一视角输入 |

## 为什么重要

- **表征接近动作空间的受控证据：** 在 LARYBench（CALVIN、VLABench、RoboCOIN、AgiBot-Beta）冻结 ResNet-18 动作回归探针（Appendix F）中，输入从 RGB → RGB-D → RGB-DF 的平均验证 MSE 从 **0.28 → 0.26 → 0.22** 单调下降，说明显式深度 + 光流显著拉近视觉表征与末端动作空间的距离。
- **继承视频先验的投影 4D 路线：** 相比需要多视角、场景特定优化的 NeRF / 3DGS 或仅预测静态法向的 RGB-DN（如 TesserAct），RGB-DF 保持与 2D 网格对齐，既可直接反投影为度量 **3D scene flow**，又能直接复用 **Wan2.2-TI2V-5B** 视频扩散先验。
- **推理延迟解耦设计：** 世界模型骨干仅做 **$N{=}1$ 次前向** 提取内部 4D 潜特征（990 ms），轻量 Flow Former（4 ms）+ 4 步 Euler ODE 动作头（8 ms）预测 $K{=}10$ 步动作块，在 50 Hz 底层执行下达成 **~9 Hz 等效闭环控制**，避开「先多步生成完整视频再运行 IDM」的在线阻塞。
- **真机双臂灵巧手自遮挡场景收益明显（原文口径）：** 在 54-DoF TIANJI M6 + WUJI Hand 平台 6 任务（35 trials）中，动态交互与高精度任务拉开差距——Hand-over **28.57%** vs $\pi_0$ **2.86%** / $\pi_{0.5}$ **0.00%**、Lid Placement **65.71%** vs DP **57.14%**（指标以原文任务与硬件设定为准，非跨库统一榜单）。
- **与 [MECo-WAM](./paper-meco-wam-4d-geometry-cotraining.md) 形成部署光谱：** RynnWorld-4D 在 **推理期保留三分支 4D 潜特征**；MECo-WAM 则在 **训练期引入 4D 专家、推理期零几何开销**。

## 核心原理与方法栈

### 1. RGB-DF 投影 4D 与度量 3D 场景流反投影（§3.2）

给定单帧 RGB-D 观测与语言指令，模型同步生成 RGB、深度序列 $D_t$ 与光流序列 $\mathbf{f}_{opt}=[\Delta u, \Delta v]^\top$。在相机内参矩阵 $\mathbf{K}$ 下，像素 $\mathbf{p}_t=[u,v,1]^\top$ 反投影为相机系 3D 点云，并结合光流追踪至下一帧对应 3D 位置：

$$\mathbf{P}_t = D_t(u,v)\cdot \mathbf{K}^{-1}\mathbf{p}_t, \qquad \mathbf{P}_{t+1}=D_{t+1}(u+\Delta u, v+\Delta v)\cdot \mathbf{K}^{-1}\bigl(\mathbf{p}_t+[\Delta u,\Delta v,0]^\top\bigr)$$

由此得到逐点度量 3D 场景流 $\mathbf{f}_{3D}=\mathbf{P}_{t+1}-\mathbf{P}_t$；工程可视化中采用深度梯度阈值 $\|\nabla D\| > \tau$ 过滤深度跳变边缘的飞点伪影。

### 2. 三分支 DiT、Joint Cross-Modal Attention 与三阶段训练（§3.3, §4.1.1）

| 模块 | 方法要点（基于论文 §3.1, §3.3, §3.4, §4.1） |
|------|------|
| **输入条件** | 单帧 **RGB-D**（深度与光流第一帧作干净条件潜变量，光流首帧为零流）+ 语言指令 |
| **Tri-branch DiT 骨干** | 扩展 30 层 **Wan 2.2-TI2V-5B**（$d{=}3072$，FFN $14{,}336$，因果 VAE $4\times$ 时间压缩：$81\times 480\times 640 \to T{=}21$ 潜帧）；RGB / Depth / Flow 拥有独立权重与 FFN（防止共享 FFN 导致的表征干涉），文本交叉注意力 K/V 在三分支间共享 |
| **Joint Cross-Modal Attention（JA）** | 在第 `0, 3, 6, ..., 27` 层（每 3 层共 **10 个**）自注意力后插入：注入零初始化模态嵌入 $\bm{e}^m$ 与分支 $\operatorname{LN}^m$；每分支产出 1 组 Q 与 1 份共享 K/V（参数从 $18d^2$ 降至 $12d^2$/block）；将 token 重排为 $[B\cdot T, S, d]$ 并施加 **帧内掩码 + 3D RoPE**，仅查询互补模态 $j\neq m$ |
| **防鞍点死锁门控** | 输出投影 $\operatorname{OutProj}_l^m \equiv 0$ 零初始化，搭配初始化为 $1$ 的可学习门控 $\tanh(g_l^m)$：$\hat{\bm{z}}_l^m = \bm{z}_l^m + \tanh(g_l^m)\cdot \operatorname{OutProj}_l^m(\bm{A}_l^m)$，保证热启平稳且避免 ControlNet 双零初始化在原点的梯度死锁 |
| **三阶段训练与共享噪声** | **Stage 1** 独立模态适应（$\text{lr}=2\times 10^{-5}$，$\lambda_{\text{flow}}=0.5$）；**Stage 2** 冻结主干仅训 JA 与模态嵌入（$\text{lr}=5\times 10^{-5}$，Branch Dropout $p_{\text{drop}}=0.2$）；**Stage 3** 全参联合 SFT（$\text{lr}=1\times 10^{-5}$，$p_{\text{drop}}=0.1$）。三分支全程共享同一高斯噪声 $\bm{\epsilon}^{\text{rgb}}=\bm{\epsilon}^{\text{depth}}=\bm{\epsilon}^{\text{flow}}$，Branch Dropout 仅作用于 `{depth, flow}` 且从不丢弃 RGB |
| **Rynn4DDataset 1.0** | **2.544 亿+ 帧**（Epic-Kitchens / EgoVid + RoboMIND / RDT-1B / Galaxea / RoboCoin / AgiBot）；使用 **Qwen3-VL**（1 FPS / 5s 切片）打标文本、**Depth Anything 3**（`DA3NESTED-GIANT-LARGE-1.1`，短边上限 392 px，裁剪 $[0.0, 5.0]\text{ m}$ 量化 8-bit）打标深度、**DPFlow**（25 FPS 色轮编码）打标光流 |
| **RynnWorld-4D-Policy** | 冻结世界模型，在扩散步 **$t{=}500$** 单次前向抽取 **Block 15** 三分支隐状态拼接为 $F_p \in \mathbb{R}^{B\times T\times 3C\times H\times W}$（$3\times 3072 = 9216$ 维）；经 **Flow Former**（帧级空间交叉注意力 + 时间自注意力）压缩后，连同文本嵌入 $l_{\text{emb}}$ 与 54 维本体状态 $p_0$ 驱动 **CFM 动作头（4 步 Euler ODE）** 输出 $K{=}10$ 步 54-DoF 动作块 |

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

## 工程实践

- **开源边界与本地资产：** [官方仓库](https://github.com/alibaba-damo-academy/RynnWorld-4D)（Apache-2.0）已公开世界模型 3 阶段训练/推理代码、Stage-3 权重（[Hugging Face](https://huggingface.co/Alibaba-DAMO-Academy/RynnWorld-4D) / ModelScope）、`rynnworld4d_policy` 训练与 OpenPI WebSocket 部署代码，以及用于冒烟测试的 `data/sample.json` 与 `data/tianji_sample/`（3 条 Pick-Place 示例）；**2.544 亿帧 `Rynn4DDataset 1.0` 全量数据集未随仓打包释放**。运行前需自行准备 `./pretrained/Wan2.2-TI2V-5B-Diffusers`（必需主干）与 `./pretrained/da3`（仅策略在线估深必需）。
- **端到端推理延迟分解（论文 Table 1，RTX 5090 + FP8 + FlashAttention 3）：**

| 推理阶段 | 耗时 (ms) | 占比 | 工程说明 |
|----------|-----------|------|----------|
| Depth Estimation（DA3） | 85 | 7.7% | 策略单帧在线估深（`WanFeatureExtractor` 支持 `da3_quantize`） |
| VAE Encoding & Latent Prep | 18 | 1.6% | 因果 VAE 编码条件帧 |
| **RynnWorld-4D 单步前向** | **990** | **89.5%** | 仅跑到 Block 15 即提前中止（`_StopForward` hook），主要算力瓶颈 |
| Feature Reshape & Concat | 1 | 0.1% | 拼接三分支特征至 9216 维 |
| Flow Former（`Video_Former`） | 4 | 0.4% | 压缩为 `(B, 224, 384)` 时空 token |
| Action Flow Matching Head | 8 | 0.7% | 4 步 Euler ODE 采样 $K{=}10$ 动作块 |
| **单次规划总计** | **1,106** | **100%** | 规划频率 ~0.9 Hz，配 50 Hz 异步执行 chunk 实现 **~9 Hz 等效闭环** |

- **源码实现细节与配置对照：**
  - `rynnworld4d_policy` 训练默认使用 `batch_size=1`（受限于冻结 3 分支 5B 主干，单卡约占 ~43 GB 显存），`rynnworld4d_policy/README.md` 说明可用 `224x224` 随机裁切将策略训练提速约 3×；而 `train_config.yaml` 默认 `wan_height=480, wan_width=640`，服务端 `serve_rynnworld4d_policy.py` 会把客户端发来的原始图像（如 `720x1280`）中心裁切到 `480x640` 并归一化至 `[-1, 1]`。
  - 上下文输入拼接 `[goal(1), state_images(224), proprio(1)]` 共 226 tokens，其中 `proprio_emb` 接入的是真实关节反馈 `observation.state`（54 维）而非控制指令；服务端默认跳过重复加载主干 EMA，仅覆盖可训练头（`Video_Former` + flow head）的 EMA 权重并读取预计算 UMT5 文本嵌入。
- **真机硬件与遥操作栈（Appendix A）：** 双 7-DoF TIANJI M6 机械臂 + 双 20-DoF WUJI 灵巧手（54-DoF）+ RealSense D435i FPV 相机；采数时用 5 个 HTC Vive Tracker（Pinocchio IK + Ruckig 200 Hz 平滑）与 Manus 数据手套（21 点 MediaPipe 重定向 + EMA 平滑）；策略以 50 Hz 发指令经 LCM 传给 500 Hz 底层接口，链路延迟控制在 18–30 ms。

## 实验与评测

### 1. 4D 世界建模量化对比与消融（论文 Table 4，50 条 held-out 测试序列）

| 方法 | RGB SSIM ↑ | RGB PSNR ↑ | RGB LPIPS ↓ | Depth AbsRel ↓ | Depth $\delta_1$ ↑ | Flow AEPE ↓ |
|------|-----------|-----------|------------|----------------|-------------------|-------------|
| Wan-2.2-TI2V-5B | 0.593 | 14.54 | 0.489 | N/A | N/A | N/A |
| Free4D | 0.492 | 12.40 | 0.597 | 0.804 | 0.179 | N/A |
| TesserAct | 0.693 | 16.91 | 0.335 | 0.699 | 0.279 | N/A |
| 4DNeX | 0.649 | 14.47 | 0.404 | 0.423 | 0.327 | N/A |
| **RynnWorld-4D（完整）** | **0.754** | **17.85** | **0.269** | **0.310** | **0.610** | **0.170** |
| *消融：Independent Branches* | 0.683 | 17.26 | 0.346 | 0.737 | 0.245 | 0.247 |
| *消融：w/o Modality Adaptation* | 0.699 | 17.85 | 0.303 | 0.507 | 0.479 | 0.231 |
| *消融：w/o 4D Pre-training* | 0.651 | 16.25 | 0.344 | 0.797 | 0.263 | 0.729 |
| *消融：w/o RoPE in JA* | 0.710 | 17.10 | 0.295 | 0.420 | 0.450 | 0.210 |
| *消融：Shared FFN* | 0.695 | 16.50 | 0.320 | 0.580 | 0.380 | 0.280 |

### 2. 六任务真机成功率与模态消融（论文 Table 5，35 trials / 120s 上限，200 ep/task 预算）

| Method | Dual Picking | Block Push | Hand-over | Bimanual Lift | Lid Place | Bowl Stack |
|--------|-------------|------------|-----------|---------------|-----------|------------|
| DP | 77.14 | 85.71 | 17.14 | 88.57 | 57.14 | 57.14 |
| $\pi_0$ | 88.57 | 94.29 | 2.86 | 91.43 | 34.29 | 51.43 |
| $\pi_{0.5}$ | 94.29 | 100.00 | 0.00 | 94.29 | 37.14 | 42.86 |
| VPP | 85.71 | 91.43 | 5.71 | 94.29 | 57.14 | 51.43 |
| Mimic-Video | 80.00 | 88.57 | 8.57 | 91.43 | 51.43 | 54.29 |
| TesserAct\*（同 Flow Former 头） | 91.43 | 94.29 | 17.14 | 94.29 | 57.14 | 60.00 |
| Wan-2.2-TI2V-5B\*（同 Flow Former 头） | 77.14 | 91.43 | 14.29 | 91.43 | 57.14 | 60.00 |
| **RynnWorld-4D-Policy** | **94.29** | **97.14** | **28.57** | **97.14** | **65.71** | **65.71** |
| *消融：ResNet-18 encoder* | 71.43 | 88.57 | 11.43 | 85.71 | 51.43 | 60.00 |
| *消融：RGB only* | 77.14 | 91.43 | 14.29 | 91.43 | 57.14 | 60.00 |
| *消融：RGB + Depth* | 91.43 | 91.43 | 28.57 | 97.14 | 60.00 | 62.86 |
| *消融：RGB + Optical Flow* | 85.71 | 88.57 | 20.00 | 88.57 | 54.29 | 62.86 |

### 3. LARYBench 表征动作回归探针（Appendix F Table 6，MSE ↓）

| 模态输入（冻结 ResNet-18 探针） | Avg. | CALVIN | VLABench | RoboCOIN | AgiBot-Beta |
|------|------|--------|----------|----------|-------------|
| RGB（6 ch） | 0.28 | 0.35 | 0.08 | 0.18 | 0.52 |
| RGB-D（8 ch） | 0.26 | 0.30 | 0.07 | 0.15 | 0.50 |
| **RGB-DF（10 ch）** | **0.22** | **0.25** | **0.06** | **0.10** | **0.47** |

## 结论

**RynnWorld-4D 的核心主张是「外观、深度与光流必须通过三分支同步扩散共同演化」，而真正让 5B×3 规模世界模型能上机的工程设计是 Policy 只做 $t{=}500$ 单次前向抽 Block 15 特征——把 4D 生成保真与闭环控制频率解耦。**

1. **三分支解耦 + 帧内 JA + 3D RoPE 缺一不可** — 共享 FFN（$\delta_1: 0.610 \to 0.380$）、去掉 Stage 1（$0.610 \to 0.479$）、去掉 JA（$0.610 \to 0.245$）或去掉 4D 预训练（AEPE $0.170 \to 0.729$）均造成剧烈退化；非共享分支容量与分阶段课程是同步 4D 生成成立的前提。
2. **光流补足了静态几何缺失的跨帧运动线索** — 即使接同一个 Flow Former 解码器，仅预测深度+法向的 TesserAct\* 在高精度对齐（Lid/Bowl 57.14%/60.00%）和动态交接（Hand-over 17.14%）上仍落后 RGB-DF（65.71%/65.71% 与 28.57%），LARYBench 探针 MSE（0.26→0.22）亦印证光流更贴近动作变化率。
3. **收益集中于高 DoF 自遮挡与精准对位任务** — 在基线已近饱和的 Dual Picking / Block Pushing 上差距有限，真正拉开身位的是 Hand-over（28.57% vs $\pi_0$ 2.86%）与 Lid/Bowl（+8.57 pp vs 次优 DP），这是显式弥补夹爪中心化预训练偏置而非全面替代 VLA。
4. **部署瓶颈已清楚定位在扩散骨干（89.5%）** — RTX 5090 FP8 下单次前向需 1,106 ms（其中世界模型 990 ms），靠 $K{=}10$ 动作块在 50 Hz 下换取 ~9 Hz 闭环，尚不适合需要百赫兹级高频力/触反馈的动态冲击任务。
5. **定位对照** — 与 [MECo-WAM](./paper-meco-wam-4d-geometry-cotraining.md) 构成「推理保留 4D 生成 vs 训练加 4D、部署零几何」的两端；与同院系 [RynnBrain 1.1](./paper-rynnbrain-1-1.md) 构成「4D 世界模型预测与单目灵巧操作策略 vs 跨本体感知–推理–VLA 脑」的互补分支。

## 与其他工作对比

| 工作 | 关系与核心差异 |
|------|----------------|
| **[MECo-WAM](./paper-meco-wam-4d-geometry-cotraining.md)** | MECo **训练期引入 4D 专家、部署期拆除为零几何开销**；RynnWorld-4D 在 **推理期保留三分支 4D 单步前向** |
| **TesserAct（RGB-DN）** | 预测 RGB + 深度 + **静态表面法向**；RynnWorld-4D 将法向换为 **光流** 以显式表达跨帧 3D scene flow |
| **Cosmos / Wan 2.2 2D WM** | 仅 2D 像素预测，缺显式深度/光流；同解码头下 Wan-2.2\* 在 Hand-over 仅 14.29% vs 本作 28.57% |
| **4DNeX / Free4D / 3DGS** | 偏点图或 4DGS 场景重建/优化；RynnWorld-4D 保持 2D 网格对齐的 RGB-DF 形式以直接对接视频扩散与单帧输入 |
| **[EmbodiedGen V2](./paper-embodiedgen-v2-sim-ready-world-engine.md)** | 面向仿真环境资产生成（可碰撞可交互）；RynnWorld-4D 面向像素–几何–运动潜空间预测与真机策略特征抽取 |

## 常见误区与局限

- **误区 1：以为上机控制必须先多步生成完整 RGB-DF 视频** — 策略分支仅在 $t{=}500$ 做 **一次前向** 截取 Block 15 特征，不运行 50 步采样也不做 VAE 解码；多步采样仅用于世界模型视频可视化评测（`inference-sft.py`）。
- **误区 2：把 Rynn4DDataset 1.0 的深度/光流视为传感器真值** — 2.544 亿帧的深度与光流均来自 DA3 与 DPFlow **伪标注**，且光流在训练中经 Middlebury 色轮压缩进 RGB MP4（Appendix F.1 指出存在量化、裁剪与编解码误差，仅在评测 AEPE 时反解码估算）。
- **局限 1：算力门槛与控制频率天花板（§5 Limitation）** — 即使单步抽取，三分支 5B DiT 在 RTX 5090 FP8 下仍耗 990 ms（总 1,106 ms），规划刷新仅 ~0.9 Hz（等效 9 Hz 依赖 10 步开环执行块），难以直接承担超高速或高频接触切换任务，且 Hand-over 绝对成功率仍仅 28.57%。
- **局限 2：单目第一视角假设与多机扩展未解决（§5 Limitation）** — 模型主要围绕第一视角单目 RGB-D 优化，多视角相机几何一致性、多机器人协同以及长程（>120s）4D 记忆/闭环纠偏尚未系统验证。
- **局限 3：全量 2.544 亿帧数据未随仓释放** — 仓库公开了代码、Stage-3 权重与小规模样本，复现大规模 4D 预训练仍需自备原始开源数据集与伪标签生成管线。

## 关联页面

- [wm-action-consequence-category-03-geometry-4d](../overview/wm-action-consequence-category-03-geometry-4d.md) — 显式 4D 生成代表
- [世界模型物理保真度输出轴](../overview/world-model-physics-fidelity-outputs.md) — 「几何/运动信号」族
- [动作后果技术地图](../overview/robot-world-models-action-consequence-technology-map.md) — 像素/几何/环境三层索引
- [World Action Models](../concepts/world-action-models.md) — Policy 头与 WAM 交界
- [Generative World Models](../methods/generative-world-models.md) — Wan 系视频扩散先验
- [VLA（Vision-Language-Action）](../methods/vla.md) — 通用视觉–语言–动作策略对比背景
- [π₀ 策略](../methods/pi0-policy.md) — 论文真机六任务对比的流匹配基线策略
- [MECo-WAM](./paper-meco-wam-4d-geometry-cotraining.md) — 推理高效几何 WAM 对照
- [EmbodiedGen V2](./paper-embodiedgen-v2-sim-ready-world-engine.md) — 仿真可交互环境世界引擎对照
- [Deform360](./paper-deform360-deformable-visuotactile-dataset.md) — 可变形体 3D 粒子对照数据
- [RynnBrain 1.1](./paper-rynnbrain-1-1.md) — 同达摩院 Rynn\* 线的具身基础模型 / VLA 脑
- [国内具身开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) — 本页对应的国内具身开源条目入口
- [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) — 同机构开源项目索引

## 参考来源

- [RynnWorld-4D 论文精读归档（arXiv:2607.06559）](../../sources/papers/rynnworld_4d_arxiv_2607_06559.md)
- [RynnWorld-4D 官方源码归档](../../sources/repos/rynnworld-4d.md)（<https://github.com/alibaba-damo-academy/RynnWorld-4D>）
- [具身智能研究室 · 世界模型动作后果专题导读（2026-07）](../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md)
- [具身智能研究室 · 世界模型物理保真度导读（2026-07-27）](../../sources/blogs/wechat_embodied_ai_lab_world_model_physics_fidelity.md)
- [RynnBrain 1.1 论文摘录（arXiv:2607.17977）](../../sources/papers/rynnbrain_1_1_arxiv_2607_17977.md)
- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [RynnWorld-4D 论文（arXiv:2607.06559）](https://arxiv.org/abs/2607.06559)
- [RynnWorld-4D 项目页](https://alibaba-damo-academy.github.io/RynnWorld-4D.github.io)
- [RynnWorld-4D 官方代码仓库（GitHub）](https://github.com/alibaba-damo-academy/RynnWorld-4D)
- [RynnWorld-4D 模型权重（Hugging Face）](https://huggingface.co/Alibaba-DAMO-Academy/RynnWorld-4D)
- [MECo-WAM 论文实体](./paper-meco-wam-4d-geometry-cotraining.md)
- [RynnBrain 1.1 论文实体](./paper-rynnbrain-1-1.md)
