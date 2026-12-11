---
type: method
tags: [human-motion, text-to-motion, diffusion, autoregressive, spatial-control, smpl-x, real-time, eth-zurich]
status: complete
updated: 2026-12-11
related:
  - ./diffusion-motion-generation.md
  - ./hy-motion-1.md
  - ./genmo.md
  - ../formalizations/probability-flow.md
  - ../entities/awesome-text-to-motion-zilize.md
  - ../entities/paper-molingo.md
  - ../entities/phc.md
  - ../entities/amass.md
  - ../methods/motion-retargeting-gmr.md
sources:
  - ../../sources/papers/dart_control_arxiv_2410_05260.md
  - ../../sources/repos/zkf1997_dart.md
  - ../../sources/sites/dart-control-project.md
original:
  - ../../sources/papers/dart_control_arxiv_2410_05260.md
  - ../../sources/repos/zkf1997_dart.md
summary: "DART（DartControl，ICLR 2025）：重叠运动原语上的潜扩散自回归模型，在在线文本流与历史条件下实时合成任意长 SMPL-X 运动，并在同一潜空间用噪声优化或 RL 实现空间/场景约束控制。"
---

# DART（DartControl：实时文本驱动人体运动控制）

**DART**（*DartControl: A Diffusion-Based Autoregressive Motion Model for Real-Time Text-Driven Motion Control*，Kaifeng Zhao / Gen Li / Siyu Tang，ETH Zürich，**ICLR 2025**；[arXiv:2410.05260](https://arxiv.org/abs/2410.05260)，[项目页](https://zkf1997.github.io/DART/)，[代码](https://github.com/zkf1997/DART)）把 **人体运动** 建模为 **重叠短原语的自回归 rollout**，用 **运动原语 VAE + 潜扩散** 在 **文本 + 历史** 条件下在线生成；并在已学的 **realistic 潜空间** 上叠加 **梯度噪声优化** 或 **RL 策略**，统一支持 **长文本组合、in-between、路点到达与场景几何** 等空间任务。单卡 RTX 4090 上生成 **>300 FPS**，相对离线时序组合基线（如 FlowMDM）强调 **在线实时**。

## 一句话定义

**短原语潜扩散自回归生成器 + 潜噪声空间上的后验空间控制**，把「流式文本语义」与「几何/场景目标」放进同一人体运动先验框架。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DART | Diffusion-based Autoregressive motion primitive model for Real-time Text-driven motion Control | 本文方法名（DartControl 简称） |
| VAE | Variational Autoencoder | 将运动原语压缩到紧凑潜空间 |
| SMPL-X | SMPL eXpressive | 带手/脸的参数化人体模型；DART 每帧 276 维表示 |
| RL | Reinforcement Learning | 在潜噪声动作空间学习路点等控制策略 |
| SDF | Signed Distance Field | 场景几何距离场，用于人体–场景接触/碰撞正则 |
| CFG | Classifier-Free Guidance | 训练时随机 mask 文本，推理时放大文本条件强度 |
| AMASS | Archive of Motion Capture as Surface Shapes | 训练用大规模 SMPL 人体运动库 |
| T2M | Text-to-Motion | 文本条件三维人体运动生成任务族 |

## 为什么重要？

- **在线长序列：** 多数 T2M 方法输出 **孤立短 clip**；DART 用 **原语自回归** 接 **在线文本流**，可稳定生成分钟级连续动作（jog / dance / cartwheel 等），并处理 **动作边界态**（如 kneel down 触地后波动）。
- **实时性：** 仅 **10 步扩散** + 短原语（$H{=}2,F{=}8$）使单卡 **>300 FPS** 成为可能，适合交互 demo 与 RL 闭环控制（路点策略 **~240 FPS**）。
- **统一空间控制接口：** 不需为每种空间目标收集 **配对控制–运动** 数据（对比 CloSD 等）；在 **motion-only** 预训练后，把 DDIM 采样视作 $\mathbf{Z}_T \mapsto$ 运动 的确定性映射，再优化或学习 $\mathbf{Z}_T$。
- **机器人链路相邻：** 输出 **SMPL-X 运动学轨迹**，可经 [GMR](./motion-retargeting-gmr.md) 等重定向到人形；项目页演示 **DART + [PHC](../entities/phc.md)** 可减轻穿模/滑步等运动学 artifact（仍非端到端 WBC）。

## 主要技术路线

### 1. 重叠运动原语表示

长序列 $\mathbf{M}=[\mathbf{H}_{seed},\mathbf{X}^1,\ldots,\mathbf{X}^N]$ 由重叠原语拼接：第 $i$ 个原语含历史 $\mathbf{H}^i$（与上一原语末 $H{=}2$ 帧重叠）与未来 $\mathbf{X}^i$（$F{=}8$ 帧）。每帧 **276 维** SMPL-X 过参数化向量：根平移 $t \in \mathbb{R}^3$、6D 根朝向 $R \in \mathbb{R}^6$、21 个局部关节 6D 旋转 $\theta \in \mathbb{R}^{21 \times 6}$、22 个关节位置 $J \in \mathbb{R}^{22 \times 3}$ 及三者的一阶时间差分 $(dt, dR, dJ)$；原语在 **首帧骨盆** 局部坐标系 canonicalize（$X$ 轴为左髋到右髋水平投影，$Z$ 轴竖直向上，$Y=Z\times X$）。与 [HY-Motion 1.0](./hy-motion-1.md) 类似，**刻意不同于 HumanML3D 263 维**，直接保留关节旋转以兼容动画管线，并保留关节位置通道以服务防滑步与空间约束控制。

### 2. 潜扩散自回归生成

| 模块 | 作用 |
|------|------|
| **原语 VAE** $\mathcal{E}/\mathcal{D}$ | 7 层带跳跃连接的 Transformer（`h_dim=256`、`ff_size=1024`、4 头、`gelu`，潜变量 256 维）；以极小 KL 权重（$w_{KL}=10^{-6}$）保持表达力，并用一阶差分辅助损失（$w_{aux}=100$）与 SMPL 关节一致性损失缓解 AMASS 抖动/毛刺 |
| **潜去噪器** $\mathcal{G}$ | 预测干净 $\hat{\mathbf{z}}_0$；条件：扩散步 $t$（10 步 DDPM + cosine schedule）、**CLIP 文本**、历史 $\mathbf{H}$；用 $L_{simple} + w_{rec}L_{rec} + w_{aux}L_{aux}$ 训练 |
| **训练技巧** | 文本 10% mask → **CFG**（推理 $w=5.0$）；三阶段 **scheduled training**（全真值历史 → 线性引入 rollout 历史 → 全 rollout 历史）缓解长序列漂移 |
| **推理** | 每原语从 $\mathbf{z}_T \sim \mathcal{N}(0,I)$ 出发 **10 步**去噪 → 解码 → 拼接 → 规范化末 $H$ 帧更新历史 |

相对 **离线** 的 FlowMDM 式全序列组合，DART 只需当前文本与短历史，**无需预知全时间线**；在 BABEL 时序组合上片段 FID `3.79`（FlowMDM `5.81`）、生成速率 `334 FPS`（FlowMDM `31 FPS`）、首帧延迟 `0.02 s`（FlowMDM `161.29 s`），256 组 AMT 盲测真实感偏好 `53.3% vs 46.7%`。

### 3. 潜空间空间控制（两条路）

借助确定性 DDIM 采样（**保持完整 10 步、不跳步**，跳步会引入伪影），将 $\text{ROLLOUT}(\mathbf{Z}_T, \mathbf{H}_{seed}, C)$ 视作从初始噪声到合法运动的可微映射：

**优化（Alg. 2）：** 对噪声列表 $\mathbf{Z}_T$ 做梯度下降（Adam + 单位梯度归一化 + 学习率线性退火），最小化 $\mathcal{F}(\Pi(\text{rollout}(\mathbf{Z}_T)), g) + cons(\text{rollout}(\cdot))$。实例：

- **In-between：** 给定起止关键帧 + 文本，优化中间过渡（HML3D 上目标误差 `0.59 cm` vs DNO `4.24 cm`）
- **人体–场景与轨迹：** 输入场景 **SDF** $\Psi(\cdot)$、文本与锚点关节目标（如坐下的骨盆位置），加穿模惩罚 $cons_{coll}$ 与足地接触正则 $cons_{cont}$；也可通过 `optim_pelvis_global_mld.py` 约束稀疏/稠密手腕或骨盆轨迹

**RL：** 把每原语初始潜噪声当作动作（4 层残差 MLP Actor/Critic，`hidden=512`，输出经 $4\tanh(x)$ 裁剪至 $[-4,4]$），PPO 在 **文本条件** 下学习到达动态路点（walk / run / hop on left leg 三种风格均达 `100%` 成功率，速率 `240 FPS`）。

### 4. 使用注意（语义与标签）

- **粗粒度整句多动作标签** 在原语级会引发 **局部可行动作的随机跳转**；应拆成 **逐动作短 prompt** 序列（可用 LLM 分解）。
- **运动学局限：** 纯 kinematic 生成在爬行等动作可能出现手/足穿模或滑步；可与物理跟踪（[PHC](../entities/phc.md)）或下游人形控制器联用。

## 流程总览

```mermaid
flowchart TB
  subgraph represent [运动原语表示]
    seed["种子历史 H_seed"]
    prim["重叠原语 P^i = H^i + X^i<br/>H=2, F=8 · SMPL-X 276D/帧"]
    seed --> prim
  end

  subgraph gen [潜扩散自回归生成]
    vae["原语 VAE 编码/解码"]
    denoise["潜去噪器 G<br/>CLIP 文本 + 历史 · 10 步"]
    roll["Rollout：拼接 X^i · 更新历史"]
    text["在线文本流 c^1…c^N"]
    vae --> denoise
    text --> denoise
    denoise --> roll
    roll --> prim
  end

  subgraph control [潜空间空间控制（可选）]
    opt["梯度噪声优化<br/>in-between · 场景 SDF"]
    rl["RL 策略 · 潜噪声动作<br/>路点到达"]
    goals["空间目标 g<br/>关键帧/路点/锚点关节"]
    goals --> opt
    goals --> rl
    roll --> opt
    roll --> rl
  end

  subgraph downstream [下游（可选）]
    retarget["GMR 等重定向 → 机器人"]
    phc["PHC 物理跟踪精炼"]
    roll --> retarget
    roll --> phc
  end
```

## 源码运行时序图

入口：训练原语 VAE 与潜去噪器 `python -m mld.train_mvae ...` 与 `python -m mld.train_mld ...`；离线与交互文本 rollout `source ./demos/rollout.sh`（`mld.rollout_mld`）与 `source ./demos/run_demo.sh`（`mld.rollout_demo`）；潜噪声优化 `source ./demos/inbetween_babel.sh`（`mld.optim_mld`）与 `source ./demos/scene.sh`（`mld.optim_scene_mld`）；RL 路点控制 `python -m control.train_reach_location_mld ...` 与 `source ./demos/goal_reach.sh`（`control.test_reach_location_mld`）；回放渲染 `python -m visualize.vis_seq --seq_path ...`。

```mermaid
sequenceDiagram
  autonumber
  participant DS as data_loaders/dataset.py
  participant MVAE as model/mld_vae.py AutoMldVae
  participant MLD as mld/train_mld.py Trainer
  participant Roll as mld/rollout_mld.py / rollout_demo.py
  participant Diff as ClassifierFreeWrapper + SpacedDiffusion
  participant Optim as mld/optim_mld.py / optim_scene_mld.py
  participant RL as control/train_reach_location_mld.py + EnvReachLocationMLD
  participant Vis as visualize/vis_seq.py

  MLD->>DS: get_batch 加载 AMASS/BABEL 或 HML3D 原语序列
  MLD->>MVAE: 冻结 encode 将未来帧压入紧凑潜向量
  MLD->>Diff: q_sample 加噪并训练 DenoiserMLP 或 DenoiserTransformer
  opt stage2 与 stage3 scheduled training
    MLD->>Diff: p_sample_loop 采样自回归 rollout 历史替代真值
  end
  Roll->>DS: SinglePrimitiveDataset 载入种子历史并 encode_text 编码文本
  loop 逐原语自回归 rollout
    Roll->>Diff: p_sample_loop 或 ddim_sample_loop 结合 CFG 采样潜向量
    Diff->>MVAE: decode 解码未来帧并 transform_primitive_to_world
    Roll->>DS: get_blended_feature 规范化末 H 帧更新历史条件
  end
  opt 潜噪声优化或 RL 路点控制
    Optim->>Diff: ddim_sample_loop_full_chain 反传关节与 SDF 损失优化 noise
    RL->>Diff: PolicyReachLocation 输出潜噪声动作交 env.step 评估奖励
  end
  Roll->>Vis: 保存 sample_0.pkl 与 smplx.npz 供 pyrender 或 Blender 渲染
```

图依据：`zkf1997/DART@bb67ae1`（2026-12-07 核对），通读了 `README.md`、`demos/*.sh`、`mld/train_mvae.py`、`mld/train_mld.py`、`mld/rollout_mld.py`、`mld/rollout_demo.py`、`mld/optim_mld.py`、`mld/optim_scene_mld.py`、`control/train_reach_location_mld.py`、`control/test_reach_location_mld.py`、`control/env/env_reach_location_mld.py`、`model/mld_vae.py`、`model/mld_denoiser.py` 与 `visualize/vis_seq.py`；未下载 Google Drive 权重与数据集，未实际运行训练或推理。

## 工程实践

- **开源与数据前置：** 仓库代码与模型权重采用 **Apache 2.0** 协议，通过 `environment.yml` 配置 `DART` conda 环境；但预训练权重与演示数据需从 README 的 Google Drive 单独下载，且必须自备 SMPL-X / SMPL-H 人体模型参数（训练另需 AMASS 与 BABEL / HumanML3D，且 HML3D 仅使用带 SMPL 真值的子集）。
- **默认原语与训练超参数：**
  - **BABEL（默认）：** 30 fps，原语配置 `mp_h2_f8_r4.yaml`（$H=2, F=8$，单序列训练最多 rollout 4 次，按动作类别重要性采样，固定男性/零体型 $\beta=0$）；**HML3D：** 20 fps，使用 `smplh` 身体类型（可视化需传 `--body_type smplh`）。
  - **VAE 与去噪器：** VAE 采用 `batch_size=128`、`lr=1e-4`、$w_{KL}=10^{-6}$、$w_{aux}=100$、`ema_decay=0.999`；去噪器采用 `batch_size=1024`、AMP 混合精度、10 步扩散、三阶段 scheduled training（`stage1/2/3_steps` 各 `100000`）与 $w_{rec}=1, w_{aux}=10^4$（不启用 SMPL 前向以提速）。
- **推理、控制与性能指标：**
  - **在线/离线文本生成：** `demos/run_demo.sh` 启动 CLI 交互实时生成；`demos/rollout.sh` 按 `action_1*num_1,...` 格式批量生成（`num_x` 为 8 帧原语数，默认 `guidance=5.0`）。单卡 RTX 4090（Ubuntu 22.04 + i7-13700K）上 BABEL 组合实测 **334 FPS**、首帧延迟 **0.02 s**、显存 **2394 MiB**。
  - **潜噪声优化：** `demos/inbetween_babel.sh`、`demos/scene.sh`（需用 `mesh2sdf` / `scenes/test_sdf.py` 预计算 Z-up、地面零高度的场景 SDF）与 `demos/traj.sh` 均使用 `respacing='ddim10'`、`optim_unit_grad=1`、`optim_anneal_lr=1`（`lr=0.05` 或场景任务 `0.01`，100–300 步）；论文报告 60 帧 100 步优化耗时约 **74 s**。
  - **RL 路点控制与可视化：** `control/train_reach_location_mld.py` 以 `256` 并行环境、目标距离裁剪 `5.0 m`、120° 视野裁剪训练 PPO，推理达 **240 FPS**；生成结果默认用 `python -m visualize.vis_seq`（`pyrender`）回放，或导入导出的 `smplx.npz` 至 Blender SMPL-X Add-on 渲染。

## 常见误区或局限

- **≠ WBC 文献里的 “DART”：** [WBC vs RL](../comparisons/wbc-vs-rl.md) 中 “DART（MPC 生成数据教神经网络）” 是 **另一套蒸馏架构**，与本文 **DartControl** 无关。
- **强依赖帧级标注与数据规模：** 模型高度依赖 BABEL 帧级动作标注来学动作切换；用 HML3D 粗句级多动作标注训练时，原语会在句子包含的多个动作间随机跳转；且受限于动捕数据规模，开放词汇（open-vocabulary）泛化仍有限。
- **单提示词边界态波动与 DDIM 跳步限制：** 可周期延拓动作（jog、cartwheel、dance）可稳定 rollout 数分钟，但具终止边界态的动作（如 `kneel down` 膝盖触地后）继续同一提示词会在边界态附近抖动；此外潜空间控制必须走满 10 步 DDIM，**不可跳步采样**，否则出现明显运动伪影。
- **≠ 端到端物理人形控制：** DART 主体在 **运动学（kinematic）SMPL-X** 域，爬行等强接触动作仍有手/足穿模与滑步；落到物理仿真或真机人形（如 G1）需串联 [PHC](../entities/phc.md) 物理跟踪或经 [GMR](./motion-retargeting-gmr.md) 重定向后再配合下游 WBC/RL 控制器。
- **空间控制算力取舍：** 梯度噪声优化通用（in-between / SDF / 关节轨迹），但比纯生成慢数个量级（分钟级）；RL 策略实时（240 FPS），但需按具体任务设计观测、奖励并重训策略。

## 关联页面

- [Diffusion-based Motion Generation](./diffusion-motion-generation.md) — 机器人域扩散运动生成；人体/机器人扩散路线对照
- [Probability Flow](../formalizations/probability-flow.md) — 潜扩散与 DDPM/DDIM 采样的数学背景
- [HY-Motion 1.0](./hy-motion-1.md) — 十亿级 DiT+流匹配 T2M；与 DART 共享「非 HumanML3D 表示」等工程选择
- [GENMO（统一人体运动估计与生成）](./genmo.md) — 估计–生成统一扩散人体模型
- [Awesome Text-to-Motion（Zilize）](../entities/awesome-text-to-motion-zilize.md) — 单人 T2M 文献索引
- [MoLingo](../entities/paper-molingo.md) — 连续 latent AR flow + SAE；离线 clip 评测与 G1+PHC 演示
- [PHC](../entities/phc.md) — DART 论文附录 H 与项目页演示的物理跟踪后处理
- [AMASS](../entities/amass.md) — DART 训练数据基础
- [General Motion Retargeting（GMR）](./motion-retargeting-gmr.md) — 人体轨迹→机器人执行接口

## 参考来源

- [DartControl 论文摘录（arXiv:2410.05260v3 全文核对）](../../sources/papers/dart_control_arxiv_2410_05260.md)
- [zkf1997/DART 代码仓库（@bb67ae1 核对）](../../sources/repos/zkf1997_dart.md)
- [DART 项目页归档](../../sources/sites/dart-control-project.md)

## 推荐继续阅读

- [论文 PDF（arXiv:2410.05260）](https://arxiv.org/pdf/2410.05260)
- [DART 项目页（视频与交互 demo）](https://zkf1997.github.io/DART/)
- [GitHub 仓库](https://github.com/zkf1997/DART)
- [FlowMDM（离线时序组合基线）](https://arxiv.org/abs/2312.11562) — 理解 DART 强调的在线/速度差异
