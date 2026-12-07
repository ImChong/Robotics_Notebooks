---

type: entity
project_id: videomimic
tags: [repo, paper, motion-retargeting, humanoid, video-imitation, reinforcement-learning, berkeley, corl-2025]
status: complete
updated: 2026-12-07
arxiv: "2505.03729"
venue: "CoRL 2025 (Best Student Paper Award)"
project: https://videomimic.github.io/
code: https://github.com/hongsukchoi/VideoMimic
summary: "VideoMimic（CoRL 2025 最佳学生论文）将日常单目人体视频联合重建为度量尺度 4D 人-场景网格，经 PyRoKi 重定向与四阶段 RL/DAgger 训练出仅凭本体感知与局部高程图即可在 Unitree G1 上爬楼梯、坐椅起立的单一情境感知全身策略。"
related:
  - ../concepts/motion-retargeting.md
  - ../methods/crisp-real2sim.md
  - ../methods/imitation-learning.md
  - ../concepts/sim2real.md
  - ./paper-hrl-stack-03-omniretarget.md
  - ../tasks/humanoid-locomotion.md
  - ./paper-zest.md
  - ./paper-notebook-visualmimic.md
  - ./holosoma.md
  - ./unitree-g1.md
original:
  - ../../sources/papers/videomimic_arxiv_2505_03729.md
  - ../../sources/repos/videomimic.md
sources:
  - ../../sources/papers/videomimic_arxiv_2505_03729.md
  - ../../sources/repos/videomimic.md
  - ../../sources/papers/omniretarget_arxiv_2509_26633.md
---

# VideoMimic

**VideoMimic**（*Visual Imitation Enables Contextual Humanoid Control*，UC Berkeley，arXiv:2505.03729，**CoRL 2025 Best Student Paper Award**，<https://github.com/hongsukchoi/VideoMimic>，<https://videomimic.github.io/>）实现从单目日常视频直接习得 **情境感知（contextual）人形全身技能** 的完整 Real-to-Sim-to-Real 管线。

## 一句话定义

VideoMimic 从单目手机 RGB 视频联合重建度量尺度 4D 人体轨迹与三维场景网格，经运动学重定向后在 IsaacGym 中通过「MoCap 预训练 → 地形条件跟踪 → DAgger 蒸馏 → 欠条件 RL 微调」四阶段训练出单一策略，仅凭本体感知、$11\times 11$ 局部高程图与根方向指令即可在 Unitree G1 真机上自适应完成上下楼梯、坐下/站起与复杂地形穿越。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 在仿真物理引擎中通过强化学习训练全身跟踪与情境控制策略 |
| SMPL | Skinned Multi-Person Linear Model | 参数化人体网格模型（姿态 $\theta$、体型 $\beta$、全局位姿 $\phi,\gamma$），提供人体身高度量锚点 |
| MPT | MoCap Pre-Training | 第一阶段在 LAFAN 动捕数据上预训练跟踪策略，用于跨越人类与机器人的形态差异 |
| DAgger | Dataset Aggregation | 第三阶段在线教师–学生蒸馏方法，把依赖参考关节角的教师策略蒸馏为仅依赖根指令与高程图的学生策略 |
| NKSR | Neural Kernel Surface Reconstruction | 将滤波插值后的场景点云重建为轻量化仿真碰撞网格的曲面重建方法 |
| Sim2Real | Simulation to Real | 将仿真中训练得到的策略零样本部署到 23-DoF Unitree G1 实体机器人 |

## 为什么重要

- **打破「平地 / 动捕」双假设：** 既往模仿学习（如 DeepMimic、H2O、ExBody2、ASAP）通常假定平地或依赖动捕棚与人工预建场景；VideoMimic 直接以手机单目视频同时恢复 **人类动作** 与 **物理场景几何**，无需为每种行为手工设计奖励函数。
- **单一策略的上下文自主切换：** 蒸馏与微调后的统一策略不再依赖目标关节角参考，而是根据躯干周围 $11\times 11$ 局部高程图与操作员给定的局部根方向指令，自动在平地行走、上下楼梯、坐椅/起立等技能间切换，并在打滑时自发出现单腿跳恢复。
- **跨领域对比基准：**
  - [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) 论文将 VideoMimic 作为主要重定向基线（软惩罚、偏地形交互，缺乏硬碰撞/物体交互约束与数据增广；OMOMO 物体交互上仅约 3.85% 成功率，地形交互约 51.75%）。
  - [CRISP](../methods/crisp-real2sim.md) 在项目页与 VideoMimic 并排对比重建质量与耗时，并指出其凸平面原语输出可直接替换 VideoMimic 四阶段中的第 1–2 阶段输入。
  - [VisualMimic](./paper-notebook-visualmimic.md) 对比其缺乏全身物体操作（loco-manipulation）；[ZEST](./paper-zest.md) 将其归为依托高程图上下文的 real-to-sim-to-real 路线，而自身聚焦无感知盲踩多接触技能。

## 核心原理与流程总览

```mermaid
flowchart LR
  video["单目 RGB 视频"] --> pre["预处理 (SAM2 / ViTPose / VIMO / BSTRO / MegaSaM)"]
  pre --> align["MegaHunter 联合优化 (度量身高锚点 + 场景缩放 alpha)"]
  align --> mesh["GeoCalib 重力对齐 + NKSR 网格化 + PyRoKi 重定向"]
  mesh --> stage12["阶段 1-2: MPT 预训练 + 地形条件 DeepMimic 跟踪"]
  stage12 --> stage34["阶段 3-4: DAgger 去关节角蒸馏 + 欠条件 PPO 微调"]
  stage34 --> real["Unitree G1 50 Hz 真机部署 (本体感知 + 11x11 高程图 + 根指令)"]
```

### 1) Real-to-Sim 4D 联合重建与重定向（论文 §3 & 附录 A）

1. **多模型预处理：** 用 Grounded SAM2 分割追踪人像，VIMO 估计逐帧 SMPL 局部姿态 $\theta_t$ 与体型 $\beta$，ViTPose 提取 2D 关节 $J_{\text{2D}}^t$，BSTRO 预测足部接触信号；场景侧采用 MegaSaM（纹理丰富）或 MonST3R（无纹理）恢复逐帧深度 $D_t$、相机位姿 $[R_t|t_t]$ 与内参 $K$。
2. **MegaHunter 联合尺度对齐：** 单目 SLAM 点云存在全局尺度模糊。VideoMimic 以 SMPL 人体身高作为度量锚点，在 JAX Levenberg–Marquardt 求解器中联合优化全局平移 $\gamma^{1:T}$、全局朝向 $\phi^{1:T}$、局部姿态 $\theta^{1:T}$ 与场景缩放系数 $\alpha$：
   $$\min_{\alpha,\gamma,\phi,\theta} \; w_{\text{3D}}\mathcal{L}_{\text{3D}} + w_{\text{2D}}\mathcal{L}_{\text{2D}} + \mathcal{L}_{\text{Smooth}}$$
   A100 上编译后处理 300 帧仅需约 $20\text{ ms}$。可选先拟合与 Unitree G1 身高匹配的 $\beta^\star$ 以缩放环境提高物理可行性（真机测试或保留真实米制尺度时关闭）。
3. **仿真就绪网格与 PyRoKi 重定向：** 通过 GeoCalib 将世界系旋转至 $+z$ 重力对齐；对点云做深度梯度去噪、人体 $\pm 2\text{ m}$ 裁剪与 $0.1\text{ m}$ 体素下采样（缩减至约 5% 点数），用 NKSR 先构建粗网格、自顶向下光线投射插值补洞后二次 NKSR 重建（300 帧约 $60\text{ s}$）。随后借助 PyRoKi 在胶囊体自碰撞/地形碰撞与足部防滑惩罚下求解 G1 关节角 $q^{1:T}$、根轨迹与连杆缩放（300 帧约 $10\text{ s}$）。

### 2) 四阶段策略学习（论文 §4 & 附录 B）

| 阶段 | 任务名（代码） | Actor 新增/移除条件 | 核心目的 |
|------|----------------|---------------------|----------|
| Stage 1 · MPT | `g1_deepmimic` | 本体 5 步历史 + 目标关节角/根姿态（无高程图） | 在 LAFAN 动捕上学会平衡与基础追踪，避免直接在带噪视频上从头学不稳 |
| Stage 2 · 地形跟踪 | `g1_deepmimic_proj_heightfield` | 零初始化残差投影接入 $11\times 11$ 高程图 | 在 123 段重建地形网格（90%）+ LAFAN（10%）上做加载均衡 DeepMimic 跟踪 |
| Stage 3 · DAgger 蒸馏 | `g1_deepmimic_root_heightfield_no_history_dagger` | **移除**目标关节角与根 roll/pitch，仅留根 $xy$/yaw 与高程图 | 消除推理期对参考动作的依赖，统一支持手柄或高层导航指令 |
| Stage 4 · 欠条件 RL 微调 | 同 Stage 3（`bc_loss_coef=0.0`） | 同 Stage 3，放宽终止阈值至 $1.2\text{ m}$ | 摆脱教师动作次优束缚，在低质量视频奖励下催生自主恢复步态 |

- **SLOPER4D 重建基准（Table 2）：** 轨迹误差 WA-MPJPE $112.13\text{ mm}$、W-MPJPE $696.62\text{ mm}$，显著优于 WHAM（$189.29 / 1148.49$）与 TRAM（$149.48 / 954.90$）；场景 Chamfer 距离 $0.75\text{ m}$（TRAM 为 $10.66\text{ m}$）。
- **MPT 消融（Fig. 6）：** 去掉 MoCap 预训练直接在带噪单目视频上从头训练，30k 迭代内整体跟踪成功率显著恶化，常在初始阶段即因失衡或参考微穿模而无法收敛。

## 源码运行时序图

入口：Real2Sim `bash real2sim/process_video.sh <video> <start> <end> <stride> g1 <height>`；仿真训练 `torchrun --nproc-per-node 2 legged_gym/scripts/train.py --task=g1_deepmimic_proj_heightfield`（分阶段脚本 `train_stage_1..4*.sh`）；仿真回放与导出 `bash simulation/videomimic_gym/legged_gym/scripts/play_terrain_policy.sh`；真机部署 `./videomimic_inference_real eth0`（或 `sim2real/scripts/start_robot.sh`）。

```mermaid
sequenceDiagram
  autonumber
  participant R2S as process_video.sh + preprocess_human.sh
  participant Recon as stage1..3 megasam / megahunter / postprocess
  participant Ret as stage4 robot_motion_retargeting.py
  participant Tr as legged_gym train.py + OnPolicyRunner
  participant Env as G1DeepMimic + ReplayDataLoader
  participant Pl as play.py PlayManager
  participant Real as videomimic_inference_real.cpp

  R2S->>R2S: 依次运行 SAM2、ViTPose、VIMO、BSTRO 提取掩码、姿态与触地
  R2S->>Recon: megasam_reconstruction.py 重建点云，megahunter_optimization.py 对齐人与场景
  Recon->>Ret: postprocessing_pipeline.py 重力标定并 NKSR 网格化，输出 background_mesh.obj
  Ret-->>Tr: PyRoKi 求解全身重定向并写出 retarget_poses_g1.h5
  Tr->>Env: task_registry.make_env 创建 G1DeepMimic 与 DeepMimicTerrain，载入参考轨迹
  loop 4 阶段训练（MCPT / Terrain RL / DAgger 蒸馏 / RL 微调）
    Tr->>Env: OnPolicyRunner.learn() 调 alg.act() 采样并步进 IsaacGym
    Env-->>Tr: 返回 obs/rewards/dones，alg.update() 更新 ActorCritic
  end
  Pl->>Env: PlayManager 载入 checkpoint 回放并启动 Viser UI
  Pl-->>Real: export_policy_as_jit() 导出 TorchScript 策略字典 .pt
  Real->>Real: 订阅 Unitree DDS rt/lowstate 与 ROS 高程点云，50 Hz 调 active_module.forward() 下发 rt/lowcmd
```

图依据：`hongsukchoi/VideoMimic@cfded6d`（2026-12-07 核对），通读 `README.md`、`real2sim/README.md`、`real2sim/docs/commands.md`、`real2sim/process_video.sh`、`real2sim/preprocess_human.sh`、`real2sim/stage2_optimization/megahunter_optimization.py`、`real2sim/stage3_postprocessing/postprocessing_pipeline.py`、`real2sim/stage4_retargeting/robot_motion_retargeting.py`、`simulation/README.md`、`simulation/videomimic_gym/legged_gym/scripts/train.py`、`play.py`、`train_stage_1..4*.sh`、`legged_gym/envs/base/robot_deepmimic.py`、`legged_gym/envs/g1/g1_deepmimic.py`、`simulation/videomimic_rl/rsl_rl/runners/on_policy_runner.py` 及 `sim2real/README.md`、`sim2real/scripts/start_robot.sh`、`sim2real/videomimic_real/videomimic_inference_real.cpp`；未下载外部数据集或权重，亦未实际运行训练与真机部署。

## 工程实践

- **开源与数据状态：** `hongsukchoi/VideoMimic`（MIT 许可，含 `real2sim/`、`simulation/`、`sim2real/`）已完整开源；123 段手机自采视频（JPEG 序列，含 88 段上下楼梯、24 段坐起与 11 段复杂地形穿越）与预训练 TorchScript checkpoint 通过 README / `download_videomimic_data.sh` 发布。仓库提示 `sim2real/` 为未彻底清理的参考实现，`train_stage_2/4` 中写死了示例 `LOAD_RUN` 需替换。
- **双环境依赖：** `real2sim/` 依赖 `vm1rs`（Python 3.12 + CUDA 12.4，运行 SAM2/ViTPose/VIMO/BSTRO/MegaHunter/PyRoKi）与 `vm1recon`（Python 3.10 + CUDA 11.8，运行 MegaSaM/GeoCalib/NKSR），由 `process_video.sh` 自动切换。
- **仿真加速与 IsaacGym 工程技巧（附录 B）：**
  - 200 Hz 物理步进 + 4 步控制降采样（50 Hz 策略），2× RTX 4090 共跑 8192 并行环境；4 层 MLP `[1024, 512, 256, 128]`，动作限幅 `8.0` 并加边界惩罚，微调学习率必须压低到 `2e-5`（从头训练用 `1e-3`）。
  - 将最大反穿透速度压低至 `0.1 m/s`，避免视觉参考轻微穿模被物理引擎猛烈弹飞；同时复制并空间分散地形，以绕开 IsaacGym 不同逻辑环境占用同一世界坐标体积时发生的跨环境碰撞 bug。
  - 终止笛卡尔连杆误差阈值逐阶段放宽：`0.3 m`（MPT）→ `0.5 m`（地形跟踪）→ `1.2 m`（RL 微调），确保在噪声与打滑下保留恢复行为。
- **真机部署配置（23-DoF Unitree G1，附录 C）：**
  - 机载 Jetson Orin NX 运行 ROS Noetic + Unitree SDK2 + LibTorch C++ 节点（50 Hz）；Fast-LIO2 与 `elevation_mapping_humanoid` 实时构建 360° 局部高程图；遥控器手柄乘固定系数生成局部坐标系目标偏移（而非全局坐标以防位置滞回）。
  - 采用低 PD 刚度防止上下楼梯与坐椅碰撞冲击：除踝关节外 $K_p=75, K_d=2$；踝关节 $K_p=20$，$K_d=0.1$（roll）/ $0.2$（pitch）。

## 结论

**核心价值在于证明「日常单目 RGB 视频 + 联合 4D 重建 + 欠条件蒸馏微调」足以训出不依赖参考回放、能在未知楼梯与座椅上自主切换技能的单一真机策略。**

1. **人体高度即度量锚点：** 用 SMPL 身高先验同时解算相机/场景缩放 $\alpha$ 与全球人体轨迹，是单目视频进入物理仿真的关键一步。
2. **先 MoCap 后视频、先条件跟踪后去参考微调：** 去掉 MPT 会导致训练崩塌；去掉 Stage 4 欠条件 RL 微调则策略受限于教师动作、缺乏恢复裕度。
3. **高程图低维接口支撑跨场景泛化，但也锁定了能力上限：** $11\times 11$ 粗高程图让上下梯与坐椅可零样本迁真机，却难以胜任精细手部操作或悬空障碍物规避。

## 局限与风险

- **单目 4D 重建脆性（论文 §7）：** MegaSaM 在低纹理白墙/强光室外易发生相机漂移与重影层，且未精细分割出的动态人体点会污染静态背景点云（如脚部埋地）；NKSR 在去噪同时可能过度平滑窄楼梯踏步边缘或产生尖刺，导致视频被人工剔除。
- **重定向局部极小值：** PyRoKi 采用软惩罚局部优化，在拥挤环境中接触匹配与碰撞规避冲突时可能陷入次优解（对照 [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) 的硬约束 Sequential SOCP）。
- **低分辨率高程图与单刚体假设：** 推理期仅见本体状态与 $11\times 11$（0.1 m 网格）高程图，缺乏 RGB-D/语义感知与悬空障碍推理能力，无法直接支撑物体灵巧操作；仿真假定环境为单一静态刚体网格，暂不支持铰接或可形变物体。
- **数据集规模限制平滑度：** 蒸馏策略仅基于 123 段视频训练，部分复杂场景仍依赖急促恢复步态，动作偶显生硬。

## 关联页面

- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — 单目视频先形成机器人参考，再通过策略学习实现闭环跟踪；视频重建精度与控制效果应分开验证。
- [Motion Retargeting](../concepts/motion-retargeting.md) — 跨形态人体到人形关节映射方法总览
- [Sim2Real](../concepts/sim2real.md) — 域随机化、低刚度控制与真机部署桥梁
- [CRISP](../methods/crisp-real2sim.md) — 凸平面原语 Real2Sim，可作为 VideoMimic 前两阶段的几何替换基线
- [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) — 硬约束交互网格重定向，论文将 VideoMimic 列为主要对照基线
- [holosoma](./holosoma.md) — Amazon FAR 人形全身 RL 与重定向工程框架
- [ZEST](./paper-zest.md) — 视频/MoCap 多接触技能的无视觉单阶段模仿路线对照
- [VisualMimic](./paper-notebook-visualmimic.md) — 补齐全身物体操作与 RGB 视觉策略的对照工作
- [Humanoid Locomotion](../tasks/humanoid-locomotion.md) — 人形复杂地形移动与攀爬任务总览
- [Unitree G1](./unitree-g1.md) — 本文 23-DoF 真机部署实验平台

## 参考来源

- [VideoMimic 论文全文精读（arXiv:2505.03729 / CoRL 2025）](../../sources/papers/videomimic_arxiv_2505_03729.md)
- [VideoMimic 官方仓库核查（hongsukchoi/VideoMimic）](../../sources/repos/videomimic.md)
- [OmniRetarget 论文基线表（arXiv:2509.26633）](../../sources/papers/omniretarget_arxiv_2509_26633.md)

## 推荐继续阅读

- 论文 PDF（CoRL 2025）：<https://arxiv.org/pdf/2505.03729>
- PMLR 会议页：<https://proceedings.mlr.press/v305/allshire25a.html>
- 项目主页：<https://videomimic.github.io/>
- 官方代码库：<https://github.com/hongsukchoi/VideoMimic>
