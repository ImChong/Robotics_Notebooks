---
type: entity
project_id: johan
tags: [paper, hand-reconstruction, hand-pose, pose-estimation, flow-matching, egocentric-vision, motion-generation, mano, hku, berkeley]
topic: [perception, motion-imitation]
status: complete
updated: 2026-12-23
arxiv: "2610.10512"
project: https://hypnosxc.github.io/JoHan-project/
code: https://github.com/HypnosXC/JoHan
weights: https://huggingface.co/HypnosXC/JoHan_pretrained
original:
  - ../../sources/papers/johan_arxiv_2610_10512.md
sources:
  - ../../sources/papers/johan_arxiv_2610_10512.md
  - ../../sources/sites/johan-project.md
  - ../../sources/repos/johan.md
related:
  - ../methods/wilor.md
  - ../concepts/mano.md
  - ../methods/macrodata-egocentric-hand-action.md
  - ../methods/diffusion-motion-generation.md
  - ../tasks/manipulation.md
  - ./dataset-hot3d.md
  - ./dataset-ho-3d.md
  - ./paper-dreamhand.md
  - ./paper-mint-ego-world-space-camera-hand-motion.md
summary: "JoHan（arXiv:2610.10512，HKU / UC Berkeley）：全帧视频条件联合 2D–3D 流匹配恢复局部手部运动序列并经 PnP 解算相机系位姿；HO3Dv3 PA-MPJPE 7.0 mm / MPJPE 32.8 mm，HOT3D AccEr 2.69 m/s²；已部分开源 ViT-H/512 推理代码与 step 145k RAW 权重。"
---

# JoHan

**JoHan（Video-Conditioned Generative Joint 2D–3D Hand Motion Recovery）**（arXiv:2610.10512v1，香港大学 / UC Berkeley）提出一种直接以单目全帧视频为条件、无需预训练逐帧姿态估计器的统一流匹配框架：同步生成对齐的局部 2D 关节轨迹与局部 3D MANO 运动序列，并通过 PnP 几何对齐恢复相机坐标系下的手部全局旋转与平移。

## 一句话定义

**JoHan 把单目视频 3D 手部运动恢复改写为「全帧视频特征条件下的联合 2D–3D 局部流匹配 + 可见性加权 2D-Guided Fusion + PnP 全局对齐」，兼顾遮挡鲁棒性、运动平滑度与推理速度。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| JoHan | Video-Conditioned Generative Joint 2D–3D Hand Motion Recovery | 本文框架：视频条件联合 2D–3D 局部手部运动生成与几何全局恢复 |
| MANO | Model with Articulated and Non-rigid defOrmations | 参数化 3D 手部模型，本文输出 45 维局部姿态与 10 维体型系数 |
| PnP | Perspective-n-Point | 利用 2D–3D 关键点对应关系与相机内参求解相机系旋转和平移 |
| PA-MPJPE | Procrustes-Aligned Mean Per-Joint Position Error | 经刚体对齐后的局部 3D 关节平均误差（mm） |
| W-MPJPE | World-space Mean Per-Joint Position Error | 按序列前两帧对齐后的世界系关节轨迹误差（mm） |
| AccEr | Acceleration Error | 预测与真值加速度误差（m/s²），衡量时序平滑度与动力学一致性 |
| AdaLN-Zero | Adaptive Layer Normalization with Zero Initialization | 用于向时空生成器注入时间步与左右手条件并零初始化门控残差的归一化模块 |
| DINOv3 | Self-Distilled Vision Transformer v3 | 本文全帧视觉特征骨干（论文主表 ViT-L/16@256；开源权重 ViT-H/16+@512） |

## 为什么重要

- **打破「先逐帧回归、再时序修补/生成」的级联瓶颈**：传统生成式手部运动方法（HMP、Dyn-HaMR、UniHand、HandFlow）仍把 HaMeR 等逐帧估计作为条件或优化初值，严重遮挡时前端误差会污染整段轨迹。JoHan 直接从全帧 RGB 与二值手部掩码联合生成 2D 与 3D 局部运动，显著降低对单帧估计器与手部裁剪框抖动的依赖。
- **2D 与 3D 的双向几何约束**：在流匹配每一步把 2D 分支当前干净预测注入 3D 分支（**2D-Guided Fusion**），配合真值框归一化坐标下的重投影一致性损失双向反传，既缓解 3D 深度歧义，又让 2D 轨迹享受 3D 运动先验带来的时序连续性。
- **高精度低开销的机器人上游参考源**：对 [动作重定向纵深路线](../../roadmap/depth-motion-retargeting.md) 与第一视角操作数据管线而言，HOT3D 上 **2.69 m/s²** 的加速度误差和 **2.03 s / 128 帧** 的单卡 H200 推理耗时（351M 参数）意味着更平滑、更省算力的上游手部运动先验——但机器人部署仍需额外的相机 SLAM、接触校验与手型重定向。

## 核心信息

| 字段 | 内容 |
| --- | --- |
| 论文标题 | Video-Conditioned Generative Joint 2D–3D Hand Motion Recovery |
| 作者 | Chen Xu, Yunqi Li, Binbin Huang, Brent Yi, Shenghua Gao, Yi Ma |
| 机构 | 香港大学（The University of Hong Kong）、加州大学伯克利分校（UC Berkeley） |
| 版本 / 日期 | arXiv:2610.10512v1（2026-10-07 提交，`cs.CV`，20 页 6 图） |
| 开源状态 | **部分开源**：已发布 ViT-H/512 推理代码（MIT）与 step 145,000 RAW 权重（JoHan MIT + DINOv3 Meta License）；未发布训练代码、训练数据、EMA 权重与 bbox refiner |
| 论文主表配置 | DINOv3 ViT-L/16，`256×256`，128 帧窗，`D=384`（2D:4 / 3D:6 块，4 头），351M 参数，300k iters EMA（ρ=0.9999），含 bbox refiner + Kalman |
| 开源推理配置 | DINOv3 `dinov3_vith16plus`，`512×512`，128 帧窗，`d_latent=640`（`trunk_rounds=6`，10 头），step 145k **RAW**，仅方框化无 refiner/Kalman |
| 外部依赖资产 | DINOv3 仓库代码、WiLoR YOLO 手检测器（`0=left, 1=right`）、MANO 左右手模型（均需按各自许可自行获取） |

## 核心原理

### 流程总览

以下流程图严格依据 arXiv:2610.10512v1 Fig. 2 与 Algorithm 1–2 绘制，展示训练/推理共用的联合流匹配主干与推理侧 PnP 全局恢复链路：

```mermaid
flowchart LR
  RGB["单目全帧 RGB 视频 (V)"] --> DINO["DINOv3 视觉骨干"]
  DET["WiLoR YOLO 手检测框 (b)"] --> MASK["二值手部掩码 (m, 训练以 p=0.3 随机丢弃)"]
  DINO --> FUSE["空间 Patch 特征 + 掩码特征 (F)"]
  MASK --> FUSE
  SIDE["左右手标签 (h)"] --> GEN2D["2D 时空生成器 f_2D (4 块)"]
  FUSE --> GEN2D
  GEN2D -->|"当前干净预测 (u_hat, c_hat)"| G2D["2D-Guided Fusion (Fourier + MLP × c_hat)"]
  FUSE --> GEN3D["3D 时空生成器 f_3D (6 块)"]
  SIDE --> GEN3D
  G2D --> GEN3D
  GEN2D -->|"10 步正弦调度欧拉更新"| OUT2D["局部 2D 关节 + 可见性 (u_hat, c_hat)"]
  GEN3D -->|"10 步正弦调度欧拉更新"| OUT3D["局部 MANO 姿态/形状 (theta_hat, beta_hat)"]
  DET --> REF["框还原 (论文版: refiner + Kalman; 开源版: 方框化)"]
  OUT2D --> REF
  REF --> DENORM["像素 2D 关键点 (q_hat)"]
  OUT3D --> MANO["MANO 正运动学 + 腕部去中心化 (J_hat - o_hat)"]
  DENORM --> PNP["PnP 求解器 + 相机内参 K"]
  MANO --> PNP
  PNP --> CAM["相机系全局旋转与平移 (R_hat, Gamma_hat)"]
```

### 局部表示与联合流匹配

1. **解耦局部 3D 与归一化 2D 状态**：
   - 3D 局部状态 $x_t^{\mathrm{3D}}=(\theta_t, \beta_t)$ 由 [MANO](../concepts/mano.md) 映射出局部 21 关节 $J_t=\mathcal{J}(\theta_t,\beta_t)\in\mathbb{R}^{21\times 3}$，剥离全局刚体位姿 $(R_t,\Gamma_t)$。
   - 2D 局部状态 $x_t^{\mathrm{2D}}=(u_t, v_t)$ 对每帧 21 关节做逐轴 min-max 归一化至 $[-1,1]^{21\times 2}$：$u_{t,j}^{a}=2\frac{q_{t,j}^{a}-\ell_t^{a}}{r_t^{a}-\ell_t^{a}}-1$，同时预测各关节可见性概率 $\hat c_t\in[0,1]^{21}$。
2. **共享时间轴的联合流插值**：在 $s\in[0,1]$ 上，以独立高斯噪声插值 $X_s^d = s X^d + (1-s)\epsilon^d$（$d\in\{\mathrm{2D},\mathrm{3D}\}$）；训练采样 $s=\operatorname{sigmoid}(\xi),\ \xi\sim\mathcal{N}(0,1)$，推理采用 10 步正弦调度 $s_i=\sin(\frac{\pi i}{2N}),\ N=10$，每步用干净预测参数化速度场 $\mathbf{v}_{\phi,s}^{d}=(\hat X_s^d - X_s^d)/(1-s)$ 并共享欧拉更新。
3. **2D-Guided Fusion（可见性加权单向引导）**：每个流步先运行 2D 分支得到 $(\hat u_s, \hat c_s)$，再计算 $G_{t,j,s}=\hat c_{t,j,s}E_{\mathrm{2D}}(\gamma(\hat u_{t,j,s}))$（傅里叶编码 $\gamma$ + MLP + 可见性加权），与对应 MANO 关节 noisy pose 拼接后投为 token；手腕和指尖的引导特征还会同时注入 shape token。训练与推理全程使用模型自身生成的 2D 引导，避免 teacher forcing 的分布失配。
4. **联合监督目标**：
   $$\mathcal{L}=\mathbb{E}[\mathcal{L}_{\mathrm{2D}}+\mathcal{L}_{\mathrm{3D}}+\lambda_{\mathrm{reproj}}\mathcal{L}_{\mathrm{reproj}}]$$
   其中 $\mathcal{L}_{\mathrm{2D}}$ 为坐标 MSE + 可见性 BCE（$\lambda_c=1$），$\mathcal{L}_{\mathrm{3D}}$ 为局部姿态 MSE（$\lambda_\theta=1$）、体型 MSE（$\lambda_\beta=0.1$）与相机系关节 MSE（$\lambda_J=100$），$\mathcal{L}_{\mathrm{reproj}}$ 在真值框归一化坐标系下对齐投影后的预测 3D 关节与预测 2D 关节（$\lambda_{\mathrm{reproj}}=1$），梯度同时回传 2D 与 3D 分支。
5. **时空生成器结构**：参考 D3DP 的三阶段注意力块（visual cross-attention → 帧内 spatial self-attention → 跨帧 temporal self-attention），空间与时间注意力均配 RoPE；时间步 $s$ 与左右手标签 $h$ 经 AdaLN-Zero 注入。全帧 DINOv3 patch 特征叠加池化/投影后的二值手部掩码特征，训练时逐帧以概率 `0.3` 随机丢弃掩码以增强遮挡/漏检鲁棒性。
6. **PnP 相机系全局恢复**：恢复像素 2D 坐标 $\hat q_t$ 后，以腕部去中心化局部 3D 关节 $\hat J_t - \hat o_t$ 求解重投影最小二乘得到 $(\hat R_t, \hat{\bm\tau}_t)$，按 MANO 绕腕旋转约定还原 $\hat\Gamma_t = \hat{\bm\tau}_t - \hat o_t$。

## 源码运行时序图

以下时序图严格对齐开源仓库 [HypnosXC/JoHan](https://github.com/HypnosXC/JoHan)（commit `25d39da`）的实际可执行入口 `johan`（`src/johan/cli.py:main`）与相关模块：

```mermaid
sequenceDiagram
  autonumber
  actor User as "CLI 用户"
  participant CLI as "cli.py:main"
  participant Ckpt as "checkpoint.py:load_model"
  participant Dino as "backbone.py:DinoFeatureExtractor"
  participant Det as "ultralytics.YOLO (detector.pt)"
  participant Samp as "sampling.py:sample_hand"
  participant Net as "HandDenoiserPerJoint / Pose2DPerJointDecoder"
  participant Geo as "geometry.py:solve_global_pose_pnp"
  User->>CLI: "johan --video ... --checkpoint ... --intrinsics FX FY CX CY"
  CLI->>Ckpt: "校验 ViT-H/512 YAML 并 strict 加载 model.safetensors"
  Ckpt-->>CLI: "net, run_config (image_size=512, subseq_len=128)"
  CLI->>Dino: "torch.hub.load(local, pretrained=False) + 加载 dino_finetuned.pt"
  CLI->>Det: "全视频解码入内存，按 32 帧批量检测左右手 (0=left, 1=right)"
  Det-->>CLI: "boxes (T,2,4), valid (T,2) + 方框化缩放"
  loop "按左右手与 windows(valid, 128) 重叠滑窗"
    CLI->>Samp: "sample_hand(net, batch, device, num_flow_steps=10)"
    Samp->>Dino: "提取全帧 bfloat16 patch 特征 (1280 维)"
    Samp->>Samp: "生成 bbox_mask，fixed seed=0 初始化 x 与 uv=(p2, conf)"
    loop "10 步正弦调度 current -> nxt"
      Samp->>Net: "联合前向 (先 2D 后 2D-Guided 3D TripleAttentionBlock)"
      Net-->>Samp: "pred_3d, p2, confidence"
      Samp->>Samp: "Euler 更新 x 与 uv"
    end
    Samp-->>CLI: "traj (MANO pose/betas), uv, conf"
    CLI->>Geo: "denormalize_2d_keypoints_minmax → 像素坐标 + solve_global_pose_pnp"
    Geo-->>CLI: "global_orient, translation (含退化保护与失败帧插值)"
  end
  CLI-->>User: "导出 predictions.npz 与元数据 predictions.json (相机系)"
```

关键复现路径与实现差异：`johan` CLI **只支持成对的 ViT-H/512 推理权重**（`checkpoint.py` 硬校验配置字段），且未包含论文中的 bbox refiner 与 Kalman 滤波（仅做方框化）；`geometry.py` 另提供默认关闭的环境变量 `HAND_PNP_HUBER`、`HAND_PNP_CONF_WEIGHT`、`HAND_PNP_CONF_DROP` 与序列加速平滑 `HAND_PNP_SMOOTH`。

## 实验与评测

### 1. HO3Dv2 / HO3Dv3 手部重建（Table 1）

3D 误差单位 mm，`Err2D` 为 `256×256` 图像上的 2D 关键点误差（px）；v3 的 HaMeR / WiLoR 为论文作者重评结果：

| 数据集 | 方法 | PA-MPJPE ↓ | PA-MPVPE ↓ | MPJPE ↓ | AUCJ ↑ | F@5 ↑ | F@15 ↑ | Err2D ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HO3Dv2 | Deformer | 9.4 | 9.1 | – | – | 0.546 | 0.963 | – |
| HO3Dv2 | HandOccNet | 9.1 | 8.8 | – | 0.819 | 0.564 | 0.963 | – |
| HO3Dv2 | AMVUR | 8.3 | 8.2 | – | 0.835 | 0.608 | 0.965 | – |
| HO3Dv2 | HaMeR | 7.7 | 7.9 | – | 0.846 | 0.635 | 0.980 | 6.51 |
| HO3Dv2 | WiLoR | 7.5 | 7.7 | – | 0.851 | 0.646 | 0.983 | 6.37 |
| HO3Dv2 | **JoHan** | **7.4** | **7.5** | – | **0.851** | **0.648** | **0.983** | **3.92** |
| HO3Dv3 | HaMeR | 7.4 | 7.3 | 54.7 | 0.851 | 0.643 | 0.978 | 6.37 |
| HO3Dv3 | WiLoR | 7.2 | 7.1 | 53.5 | 0.856 | **0.654** | 0.981 | 6.53 |
| HO3Dv3 | **JoHan** | **7.0** | **6.9** | **32.8** | **0.859** | 0.650 | **0.984** | **4.19** |

### 2. HOT3D-Clips 世界系运动（Table 2，含相机运动估计）

在 HaWoR 留出的 27 段 Aria 录屏中选取 25 段共 333 个 clips（42,990 右手帧）；`†` 表示复用 HaWoR 相机运动估计模块：

| 方法 | PA-MPJPE (mm) ↓ | W-MPJPE (mm) ↓ | WA-MPJPE (mm) ↓ | AccEr (m/s²) ↓ |
| --- | --- | --- | --- | --- |
| HaMeR† | 9.48 | 135.19 | 33.68 | 12.52 |
| Dyn-HaMR | 7.48 | 89.19 | 29.13 | 7.41 |
| WiLoR† | 6.87 | 70.37 | 24.19 | 12.47 |
| HaWoR | 6.05 | 57.18 | 17.76 | 7.14 |
| HandFlow | 5.49 | **43.00** | **16.17** | 4.18 |
| UniHand | 4.76 | 63.97 | 25.24 | 4.93 |
| **JoHan†** | **4.75** | 55.05 | 20.36 | **2.69** |

注：arXiv v1 HTML 正文讨论世界系结果时误将 Table 2 写为 "Table 3"，数值以实际表格为准。

### 3. 计算效率（Table 3，128 帧 HOT3D，单卡 H200）

不包含共享的相机运动估计耗时，仅计主手部恢复网络参数与检测/恢复耗时：

| 方法 | Params (M) ↓ | Detection (s) ↓ | Recovery (s) ↓ | Total (s) ↓ |
| --- | --- | --- | --- | --- |
| WiLoR | 630 | **0.31** | 7.21 | 7.52 |
| HaWoR | 698 | 5.09 | 4.26 | 9.35 |
| HaMeR | 670 | 31.90 | 25.80 | 57.70 |
| **JoHan** | **351** | 0.34 | **1.69** | **2.03** |

### 4. 关键消融（Table 4 / Table 6 / Table 7）

- **HO3Dv3 架构与损失消融（Table 4，ViT-B/16）**：完整模型 PA-MPJPE **7.8 mm** / Err2D **5.21 px**；去重投影损失退化至 8.2 / 5.96；改为**检测框裁剪视频**剧烈退化至 8.9 / **15.68 px**；去手掩码（仅全帧 + 左右手标签）为 8.0 / 7.8 px；纯 3D 生成 8.9 mm、纯 2D 生成 5.64 px；先训练 2D 再用**真值 2D 条件**训练 3D（Separate training）崩溃至 **12.89 mm**，加噪 teacher forcing 仍为 9.49 mm。
- **Bbox Refiner 消融（Table 6，HOT3D 42,990 帧）**：开启 refiner 后 PA-MPJPE `5.20 → 4.75 mm`、MPJPE `46.05 → 33.84 mm`、W-MPJPE `78.37 → 55.05 mm`、WA-MPJPE `26.86 → 20.36 mm`、AccEr `3.42 → 2.69 m/s²`、Err2D `5.18 → 3.27 px`。
- **真值框 HOT3D（Table 7，100 帧片段）**：无检测框误差时 JoHan 仍保持最低 PA-MPJPE（**4.70** vs HaWoR 5.47 mm）与最低 AccEr（**3.34** vs HaWoR 5.13 m/s²），W-MPJPE / WA-MPJPE（45.78 / 14.89 mm）与 HaWoR（42.95 / 13.43 mm）接近但略高。

## 结论

**一句话总判：JoHan 的核心突破在于用「全帧视频 + 联合 2D–3D 流匹配」消除了对外部逐帧姿态估计与裁剪框的依赖，换取了目前最优的局部姿态精度、运动平滑度与推理效率，但在世界系绝对轨迹上仍受限于 PnP + 外部相机的松耦合设计。**

1. **全帧条件远胜裁剪条件**：Table 4 中裁剪视频让 `Err2D` 从 5.21 飙升至 15.68 px——检测框抖动会破坏时空连续性，全帧 DINOv3 + 掩码 dropout 才是视频手部生成的正确输入姿势。
2. **必须用模型自身的 2D 引导做联合训练**：用真值 2D 条件分开训练 3D 分支会因暴露偏差崩到 12.89 mm，甚至不如纯 3D（8.9 mm）；在线生成的 2D-Guided Fusion + 双向重投影损失是联合建模生效的关键。
3. **平滑度优势不靠框平滑作弊**：即便在真值框（Table 7）下，AccEr 仍显著优于 HaWoR（3.34 vs 5.13 m/s²），证明局部运动先验真实有效。
4. **工程复现务必注意论文与开源版差异**：论文主表的 `MPJPE=33.84` / `W-MPJPE=55.05` 强烈依赖 **bbox refiner**（无 refiner 时 HOT3D MPJPE 升至 46.05、W-MPJPE 升至 78.37），而当前开源 CLI **并未发布 refiner 与 Kalman 滤波**，直接跑裸权重时不要预期复现论文主表的绝对深度误差。
5. **定位边界清晰**：它输出的是**相机系运动学手部轨迹**，不含相机 SLAM、世界系建图、接触力或物体位姿；做世界系 ego 数据集需外接相机轨迹模块，做机器人操作需另接重定向与物理验证。

## 与其他工作对比

| 方法 | 范式 / 骨干 | 是否依赖逐帧姿态估计 | 世界系输出 | 开源情况 |
| --- | --- | --- | --- | --- |
| [WiLoR](../methods/wilor.md) | 单帧 YOLO + ViT-L 回归 + 残差细化 | 否（自身逐帧） | 否（相机系） | 开源推理与权重（CC-BY-NC-ND） |
| HaWoR | 时序相机系重建 + SLAM + 运动修补 | 是（检测/裁剪流） | 是（内置相机模块） | 开源（本页作对比基线） |
| [DreamHand](./paper-dreamhand.md) | VDM 单次 clean latent 几何编码 + Ray Solver | 否（K-free） | 相机系/遮挡补全 | 待发布（截至入库日） |
| [MINT](./paper-mint-ego-world-space-camera-hand-motion.md) | GCT 单次前向联合预测相机 + 双手 | 否（用 EgoPipeline 伪标签训练） | 是（端到端刚体合成） | 已开源模型/训练/标注 |
| **JoHan** | **全帧 DINOv3 + 联合 2D–3D 流匹配 + PnP** | **否（仅需检测框掩码）** | **否（须外部相机轨迹）** | **部分开源（ViT-H/512 推理 + RAW 权重）** |

## 工程实践

- **安装与推理命令（官方 `README.md`）**：要求 Python `>=3.12`、PyTorch `>=2.7,<3`，安装 `pip install -e .` 与 `huggingface_hub` 后下载权重 `hf download HypnosXC/JoHan_pretrained --local-dir assets/JoHan_pretrained`，并自行准备 `assets/dinov3/`、`assets/detector.pt`（WiLoR）和 `assets/mano/MANO_{LEFT,RIGHT}.pkl`：
  ```bash
  johan --video /path/to/video.mp4 \
    --checkpoint assets/JoHan_pretrained/checkpoint \
    --dino-repo assets/dinov3 \
    --mano-root assets/mano \
    --detector assets/detector.pt \
    --intrinsics 1000 1000 640 360 \
    --output outputs/predictions.npz
  ```
- **输入内参与输出契约**：必须提供原始视频像素坐标系下的标定内参 `fx fy cx cy`（CLI 不做内参估计）；输出 `.npz` 数组手轴顺序为 `[left, right]`（含 `mano_pose (T,2,45)`、`mano_betas (T,2,10)`、`global_orient (T,2,3)`、`translation (T,2,3)`、`joints_2d (T,2,21,2)`、`bboxes (T,2,4)`、`valid (T,2)`），缺测帧填 NaN。
- **可选 PnP 环境变量**：若需抑制抖动或遮挡点污染，可在运行前显式开启 `geometry.py` 中默认关闭的 `HAND_PNP_HUBER`、`HAND_PNP_CONF_WEIGHT=1`、`HAND_PNP_CONF_DROP` 或序列级加速度平滑 `HAND_PNP_SMOOTH`。
- **官方验证边界（`VALIDATION.md`）**：发布仓库仅报告了 CPU 集成校验、与原始采样器 2 帧合成特征 `0.0` 最大绝对误差对齐，以及 2 帧/2 步真视频 CPU smoke run（4m46s，4 个有效观测）；**尚未公布 ViT-H/512 发布版在长视频上的精度或 GPU 性能基准**。

## 局限与风险

- **世界系轨迹精度受限**：HOT3D 主表 W-MPJPE（55.05 mm）与 WA-MPJPE（20.36 mm）落后于 HandFlow（43.00 / 16.17 mm），因 JoHan 未直接建模世界系手部运动，误差会叠加外部相机轨迹漂移。
- **开源版本缺项与配置偏移**：发布仓库未包含训练代码、训练数据、EMA 权重、bbox refiner 及 Kalman 滤波；开源权重为 `ViT-H/512 step 145k RAW`，与论文主表 `ViT-L/256 300k EMA` 不可混用或直接套用主表数字。
- **推理工程约束**：当前 CLI 仅面向单人（每侧取置信度最高检测框）、把全部解码 RGB 帧常驻内存、不支持 SLAM/世界系输出与视频渲染；长视频或多人场景需自行封装流式切窗与追踪 ID 关联。
- **许可组合风险**：JoHan 代码和模型权重为 MIT，但微调后的 `dino_finetuned.pt` 受 **Meta DINOv3 License** 约束，外部 WiLoR 检测器与 MANO 模型各有独立条款，商用前须逐项核查。
- **信息核对备注**：arXiv v1 含 AI Usage Statement（声明使用生成式 AI 辅助语言编辑、图表与部分代码实现，实验结果由作者监督运行获得）；此外外部资料若提及「忆生科技」，需注意 arXiv 原文、项目页及 GitHub README 均仅署名 HKU 与 UC Berkeley。

## 关联页面

- [WiLoR（野外 3D 手部定位与重建）](../methods/wilor.md) — JoHan 推理使用的手部检测前端与主要单帧基线
- [MANO（参数化人手网格模型）](../concepts/mano.md) — JoHan 局部 3D 姿态与体型参数接口
- [HOT3D 数据集](./dataset-hot3d.md) — JoHan 主要训练与世界系运动评测基准
- [HO-3D 数据集](./dataset-ho-3d.md) — JoHan 局部/相机系手部重建核心基准（v2/v3）
- [DreamHand](./paper-dreamhand.md) — 同期视频扩散第一视角 3D 手部运动恢复工作
- [MINT](./paper-mint-ego-world-space-camera-hand-motion.md) — 端到端世界系相机与双手运动联合估计模型
- [Macrodata Egocentric Hand-Action](../methods/macrodata-egocentric-hand-action.md) — 第一视角手部轨迹与动作评测工程管线
- [扩散动作生成](../methods/diffusion-motion-generation.md) — 生成式动作先验与流匹配/扩散方法脉络
- [Manipulation（操作任务）](../tasks/manipulation.md) — 下游灵巧操作感知消费场景
- [动作重定向纵深路线](../../roadmap/depth-motion-retargeting.md) — Stage 2 上游 3D 手部参考动作恢复数据源

## 参考来源

- [JoHan arXiv:2610.10512v1 全文通读归档](../../sources/papers/johan_arxiv_2610_10512.md)
- [JoHan 官方项目页归档](../../sources/sites/johan-project.md)
- [HypnosXC/JoHan 开源推理仓库与 Hugging Face 权重归档](../../sources/repos/johan.md)

## 推荐继续阅读

- 论文：<https://arxiv.org/abs/2610.10512>
- 项目主页：<https://hypnosxc.github.io/JoHan-project/>
- 开源推理代码：<https://github.com/HypnosXC/JoHan>
- 预训练权重：<https://huggingface.co/HypnosXC/JoHan_pretrained>
