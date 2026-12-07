# OpenCap Monocular: 3D Human Kinematics and Musculoskeletal Dynamics from a Single Smartphone Video（arXiv:2603.24733）

> 来源归档（ingest）

- **标题：** OpenCap Monocular: 3D Human Kinematics and Musculoskeletal Dynamics from a Single Smartphone Video
- **类型：** paper / monocular video / biomechanics / motion capture / OpenSim / clinical
- **arXiv abs：** <https://arxiv.org/abs/2603.24733>
- **DOI：** <https://doi.org/10.48550/arXiv.2603.24733>
- **作者：** Selim Gilon*, Emily Y. Miller, Scott D. Uhlrich（University of Utah · Movement Bioengineering Lab, MoBL）
- **项目页：** <https://utahmobl.github.io/OpenCap-monocular-project-page/>
- **代码：** <https://github.com/utahmobl/opencap-monocular>
- **产品入口：** <https://opencap.ai>（iOS app + web app + 云端处理）
- **入库日期：** 2026-06-30
- **一句话说明：** 从 **单台静态智能手机视频** 估计 **3D 骨骼运动学** 与 **肌肉骨骼动力学**（关节力矩、GRF、肌力）；以 **WHAM** 初始化后经 **物理约束优化** 精炼，再经 **OpenSim IK** 与仿真/机器学习混合管线输出临床可解释指标。

## 摘要级要点

- **问题：** 传统实验室 marker mocap + 测力台成本高、耗时长，难以在诊所/居家大规模评估运动学与动力学（如坐站过渡中的股四头肌力、行走膝内收力矩）。
- **定位：** 在既有 **双相机 OpenCap**（低成本多手机）基础上，进一步把硬件门槛降到 **单台 iPhone/iPad + 三脚架**，<1 分钟完成采集，云端 <2 分钟出运动学。
- **管线五步：** (1) ViTPose + **WHAM** 估计 2D 关键点与 SMPL 全局姿态；(2) **两阶段 PyTorch 优化** 精炼相机外参与 SMPL（重投影、脚滑/穿地、关节速度惩罚）；(3) 从精炼 SMPL 网格提取 **虚拟皮肤 marker**；(4) **OpenSim 逆运动学** 得关节角；(5) **物理仿真 + ML** 估计动力学（行走 GRF 用 gait dynamics ML；其余活动见离线 post-processing 仓库）。
- **验证：** 对标 marker mocap + 测力台；行走/深蹲/坐站。旋转 DoF **MAE 4.8°**、骨盆平移 **3.4 cm**；相对纯 CV+IK 基线旋转精度 **+48%**、平移 **+69%**；行走 GRF 精度 **≥ 双相机 OpenCap**。
- **临床用例：** (1) 坐站膝伸展力矩区分衰弱前期（阈值 ~11 Nm）；(2) 行走膝内收力矩（OA 进展指标，阈值 ~0.5% BW·ht）。
- **部署：** HIPAA 合规 web app（`https://app.opencap.ai`），NVIDIA RTX 4090 GPU 处理 10 s 视频耗时 <2 min；论文 §9 写 Apache 2.0 许可，但官方仓库 `utahmobl/opencap-monocular` 实际 `LICENSE` 与 `README.md` 为 **PolyForm Noncommercial License 1.0.0**；SMPL 模型另受 MPI 非商业科研许可限制。
- **核对范围：** 通读 arXiv:2603.24733 HTML 全文（Abstract、Author Summary、§1 Introduction、§2.1–2.6 Methods、§3.1–3.4 Results、§4 Discussion、§5 Conclusion、§6–9 与 Supplementary Appendix / Table S1）；并核对官方仓库 `utahmobl/opencap-monocular` 的 `README.md`、`LICENSE`、`installation/INSTALL_SLIM.md` 与 `run_mono_standalone.py`。
- **通读：** 已完成

## 核心摘录（面向 wiki 编译）

### 1) 采集与产品形态

| 项 | 说明 |
|----|------|
| 硬件 | 单台 iPhone/iPad + 三脚架；**静态相机**（非手持跟拍） |
| 相机位姿 | 被试前方 **45°**（前外侧视角）；全身入画；<5 m |
| 已验证活动 | 行走、深蹲、坐站（含躯干前倾/晃动、单脚减载等临床模拟变体）；**跳跃当前不支持** |
| 输出格式 | `mono.json`（OpenCap Visualizer）、`*.trc`/`*.mot`（OpenSim）、`*_scaled.osim` |

### 2) 管线、优化目标与动力学（§2.2 & Table S1）

- **Stage 0（初始化）：** ViTPose 2D 关键点与置信度 + WHAM 输出 SMPL 初值 $(\beta_0, \theta_0, \tau_0, \Gamma_0)$、相机外参 $\xi$ 及脚跟/脚趾接触概率。
- **Stage 1（体型与外参）：** 固定 WHAM 姿态，全序列联合优化 $\beta$ 与 $\xi$，最小化置信度加权 2D 重投影误差 $L_{\mathrm{repr}}$、已知身高约束 $L_{\mathrm{height}}$ 与 $\beta$ 先验正则 $L_{\beta}^{\mathrm{reg}}$。
- **Stage 2（全序列姿态精炼）：** 固定 $\beta$，联合优化 $\theta, \tau, \Gamma, \xi$，损失含 $L_{\mathrm{repr}} + L_{\mathrm{cam}} + L_{\mathrm{foot\,vel}} + L_{\mathrm{foot\,slide}} + L_{\mathrm{flat}} + L_{\mathrm{smooth}}$。
- **运行时权重切换：** 由 **Video-LLaMA3** 自动分类视频动作（Walking / Squats / STS / Other），加载 Table S1 权重预设（如滤波截止频率 6/4/4/8 Hz、重投影权重 50/50/250/50、地平约束 100/10/50/–）；未部署 Video-LLaMA3 时代码回退 `detectGait` 与 `Other`。
- **虚拟 marker 与 OpenSim IK：** 从 SMPL 网格提取 **38 个虚拟表面 marker**（静态站姿用于 OpenSim Scale，动态序列用于 IK）；采用 **33-DoF** 肌肉骨骼模型（含 6 轴样条约束膝关节，MTP 仅在物理动力学仿真中解锁）。
- **动力学后处理：** 坐站采用 CasADi 直接配点 + IPOPT/OpenSimAD 肌驱动最优控制（每足 6 个 Hunt-Crossley 接触球）；行走采用 **GaitDynamics** ML 预测 GRF 后再由物理仿真追踪求解关节力矩。
- **假设：** 相机静止、体型时不变、身高录制时录入、iOS 内参来自 2018 年后机型数据库。

### 3) 定量验证与临床用例（§2.4, §3.1–3.4）

- **验证队列：** 公开多相机 OpenCap 数据集（`simtk.org/opencap`）$n=10$ 名健康成人（5 女，26±4 岁，74±8 kg），45° 前外侧机位；每人 10 次深蹲、10 次坐站、6 次行走。
- **运动学精度：** 18 旋转 DoF MAE **4.8°**、骨盆平移 MAE **3.4 cm**，较 CV+IK 基线分别降低 4.5°（48%, $p=0.036$）与 7.6 cm（69%, $p<0.001$），与双相机 OpenCap 差距在 1° / 2 cm 内；5 次坐站后骨盆平移漂移从 CV+IK 的 **56.9 cm** 降至 **4.9 cm**。
- **行走 GRF：** 配合 GaitDynamics，垂直向 MAE **9.7% BW**，显著优于 CV+IK 的 13.6% BW（$p=0.002$；内外侧 $p=0.002$，前后向 $p=0.065$），且不逊于双相机 OpenCap（12.2–13.5% BW）。
- **临床用例 1（坐站膝伸展力矩）：** 可正确检出躯干前倾代偿导致的膝力矩下降（$p=0.015$）、髋/踝力矩上升（$p=0.003, 0.044$），与测力台金标准方向一致；平均膝伸展力矩 $r^2=0.64$、MAE **5.8 Nm**（低于 11 Nm 衰弱前期临床阈值）。
- **临床用例 2（行走膝内收力矩 KAM）：** 第一峰值 KAM MAE **0.36% BW·ht**（双相机 OpenCap 为 0.41% BW·ht），低于 0.5% BW·ht 膝 OA 进展临床阈值。

### 4) 原文局限（§4）

1. 依赖 WHAM 脚跟/脚趾接触概率，长腾空相动作（如跳跃）表现不佳；
2. 验证队列仅限年轻健康成人（$n=10$），尚需病理步态与多样人群验证；
3. 仅验证了静态 45° 前外侧视角（正/侧单视角因遮挡与面外深度缺失视觉质量更差）；
4. 静态相机、已知身高与 iOS 内参假设限制了对任意网络视频的直接泛化。

### 5) 与相关系统对比

| 系统 | 相机数 | 输出 | 动力学 | 机器人重定向 |
|------|--------|------|--------|--------------|
| 实验室 Vicon + 测力台 | 多 + marker | 金标准运动学/动力学 | 是 | 需额外导出 |
| 双相机 OpenCap | ≥2 手机 | OpenSim 运动学 + 动力学 | 是 | 非主线 |
| **OpenCap Monocular** | **1 静态手机** | OpenSim 运动学 + 动力学 | **是** | TRC/MOT 可作参考，但面向临床生物力学 |
| GVHMR / WHAM 纯回归 | 1 | SMPL 世界轨迹 | 否 | 人形 GMR 上游更常见 |
| MAMMA | 多视角同步 | SMPL-X | 否 | 高精度双人 SMPL-X 采集 |

### 6) 代码与后处理仓库（README / SimTK）

| 仓库 | 作用 |
|------|------|
| [utahmobl/opencap-monocular](https://github.com/utahmobl/opencap-monocular) | 单目视频 → 运动学（WHAM + 优化 + OpenSim IK） |
| [opencap-org/opencap-processing](https://github.com/opencap-org/opencap-processing) | 运动学后处理 + 动力学仿真 |
| [opencap-org/opencap-processing-grf](https://github.com/opencap-org/opencap-processing-grf) | 行走 GRF 混合 ML–仿真 |

- 环境：Ubuntu 20.04/22.04、Python 3.9、NVIDIA driver ≥520；见 `installation/INSTALL_SLIM.md`
- 许可：PolyForm Noncommercial 1.0.0

## 对 wiki 的映射

- 沉淀实体页：[OpenCap Monocular](../../wiki/entities/paper-opencap-monocular.md)
- 项目页归档：[sources/sites/opencap-monocular-github-io.md](../sites/opencap-monocular-github-io.md)
- 代码归档：[sources/repos/opencap-monocular.md](../repos/opencap-monocular.md)

## 参考来源（原始）

- 论文：<https://arxiv.org/abs/2603.24733>
- 项目页：<https://utahmobl.github.io/OpenCap-monocular-project-page/>
- 代码：<https://github.com/utahmobl/opencap-monocular>
- OpenCap 平台：<https://opencap.ai>
