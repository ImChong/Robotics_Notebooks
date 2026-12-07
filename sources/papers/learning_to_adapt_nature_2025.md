# Learning to Adapt through Bio-Inspired Gait Strategies for Versatile Quadruped Locomotion（Nature Machine Intelligence, 2025）

> 来源归档（ingest）

- **标题：** Learning to adapt through bio-inspired gait strategies for versatile quadruped locomotion
- **类型：** paper / quadruped locomotion / multi-gait / bio-inspired / DRL / blind sim2real
- **期刊：** Nature Machine Intelligence, vol. 7, pp. 1141–1153 (2025)
- **DOI：** <https://doi.org/10.1038/s42256-025-01065-z>
- **arXiv：** [arXiv:2412.09440](https://arxiv.org/abs/2412.09440)（v3, 2025-06-22）
- **论文页：** <https://www.nature.com/articles/s42256-025-01065-z>
- **作者：** Joseph Humphreys（University of Leeds）, Chengxu Zhou（University College London）
- **代码与数据：** <https://github.com/ihcr/learning_to_adapt>（详见 [`sources/repos/ihcr_learning_to_adapt.md`](../repos/ihcr_learning_to_adapt.md)）
- **仿真栈：** RaiSim ≥1.1.6；策略 PyTorch；Colcon 工作空间；子模块 `ihcr/bio_gait` 原链接 404，C++ 源码已内置于主仓库 `src/` 与 `srcpy/`
- **入库日期：** 2026-06-06
- **核对范围：** 通读 Nature Machine Intelligence 2025 公开全文（Abstract、Main、Results、Discussion、Methods、Data/Code Availability、References）、官方 Supplementary Information 全文（Sections S1–S7、Tables S1–S4、Figs. S1–S2）及 arXiv:2412.09440v3 PDF（共 16 页含附录公式与表格）
- **通读：** 已完成
- **一句话说明：** 在 **仅本体感知（interoceptive）** 条件下，用 **分层 DRL** 同时嵌入动物运动三要素——**步态切换策略（πG）**、**步态程序性记忆（BGS）** 与 **实时运动微调（πL）**——实现 **8 种步态** 的流畅切换与 **盲零样本** 复杂地形部署；步态选择由 **CoT / τ% / Wext / 接触跟踪误差** 等生物力学指标统一驱动。

## 相关资料（策展）

| 类型 | 链接 | 说明 |
|------|------|------|
| 官方代码 | [ihcr/learning_to_adapt](https://github.com/ihcr/learning_to_adapt) | 论文 demo 脚本、图表复现数据、`bio_gait` 子模块安装说明 |
| 同作者 UCL 路线 | [E-SDS（arXiv:2512.16446）](../../wiki/entities/paper-e-sds-environment-aware-humanoid-locomotion-rl.md) | Chengxu Zhou 等人 **人形 + 感知 VLM 奖励** 路线；本文为 **四足 + 盲本体 + 生物力学步态选择** |
| 多行为参数化对照 | [Walk These Ways（MoB）](../../wiki/entities/paper-walk-these-ways-quadruped-mob.md) | 用 **行为参数 b** 预埋多样步态；本文用 **πG 在线选 gait ID + BGS 参考** |
| 步态生成概念 | [Gait Generation](../../wiki/concepts/gait-generation.md) | CPG / 参数化 / RL 涌现步态；本文属 **显式多步态 + 生物力学切换** |

## 摘要级要点

- **问题：** 多数四足 DRL 部署 **单一固定步态**，难以像动物那样在 Froude 表征 locomotion（约占日常运动 70–90%）中 **按速度与地形切换步态**、**快速调用多种 gait**、并在 **非名义接触态** 下微调摆腿轨迹。
- **动物三要素 → 机器人模块映射：**
  1. **Gait transition strategies** → 步态选择策略 **πG**（最小化生物力学启发的切换指标）
  2. **Gait procedural memory** → **Bio-inspired Gait Scheduler（BGS）** 输出 **βL / βG**（名义与过渡参考）
  3. **Adaptive motion adjustments** → 运动策略 **πL** 结合 **状态估计器 SE** 与 **βL**，按当前状态 **偏离名义摆腿**
- **仅本体感知：** 部署 **无额外外感知**（无深度/LiDAR）；传感器经 SE 形成状态 **s** 与观测 **oL / oG**。
- **8 步态：** stand, trot, run, bound, pronk, limp, amble, hop；**Γ\* ∈ [0,7]** 由 πG 输出，与速度命令 **U^cmd = [v_x, v_y, ω_z, Γ\*]** 一并送入 BGS。
- **名义 vs 辅助步态：** trot / run 为 **名义步态**（低/高速）；bound, pronk, limp, amble, hop 为 **辅助步态**（非名义扰动、稳定性恢复）。
- **πL 训练：** **仅在平地** 训练，但凭 **βL + s** 在未见 rough terrain 上仍成功（对比无 βL 或无 SE 基线频繁失败）。
- **πG 统一指标 πG^uni：** 联合 **CoT（能耗）**、**τ%（力矩饱和）**、**Wext（外功）**、**c_avg^err（足端接触跟踪 / 稳定性代理）**；单一指标策略无法复现动物 **过渡相** 行为。
- **与动物数据对照：** 加速时 **trot↔run 过渡相**、stride frequency 随速度上升；rough terrain 上启用辅助步态；**πG^uni** 在 CoT / fgrf / Wext / stride CV 上与犬马数据趋势一致。
- **实机零样本：** 木屑、大台阶、裂缝混凝土、深石、草坡、树根、落叶、松散木材、低摩擦坡、扰动、窄木梁等；草地 CoT 相对固定 trot / run **降 18% / 30%**。

## 核心摘录（面向 wiki 编译）

### 1) 控制栈与数据流

| 模块 | 角色 | 关键 I/O |
|------|------|----------|
| **πG** | 最优步态选择 | 输入 **oG**（含 **βG**）；输出 **Γ\*** |
| **BGS** | 伪步态程序性记忆 | 由 **s** 与 **Γ\*** 生成 **βL**（给 πL）与 **βG**（给 πG）；含 **任意步态对过渡参考** |
| **SE** | 状态估计（类比小脑–中脑协调） | **σ**（IMU + 本体）→ **s** |
| **πL** | 运动执行 + 自适应微调 | **oL** 含 **βL** 与 **s**；输出关节目标 **q\*** → **PD → τ\*** |
| **训练/部署一致性** | sim2real | 控制框架 **训练与部署结构相同** |

### 2) 消融要点（locomotion 对比）

- **πL^bio**（完整） vs **πL^noβL**（无 BGS 参考） vs **πL^noSE**（观测直接取自仿真器）：
  - 平地：**v_err / c_err / ω_err** 分别约低 **15% / 21% / 10%**；
  - rough terrain：后两者 **高速/高 roughness 大量失败**，**πL^bio 全 trial 成功**（训练仍仅平地）。
- **固定 trot 遇 5% 台阶：** 无自适应摆腿导致 **基座姿态/高度持续振荡**；**πL^bio** 可恢复。

### 3) 步态选择（πG^uni）

-  demanding 速度轨迹：低速 **trot**，高速 **run**，加速段 **trot↔run 振荡** 提高 stride frequency；**v=0** 时自动 **stand** 最小化 τ% / Wext / c_err。
- rough terrain + 高加速：**bound / hop / limp** 等辅助步态介入；radar 图显示辅助步态在 **τ% / Wext / c_err** 上相对 trot/run 提升。
- **单指标 πG**（仅 CoT / 仅 τ% / 仅 Wext / 仅 c_err）均 **无法同时** 复现动物 **过渡相** 与多数据集一致性；**统一指标必要**。

### 4) 与现有 DRL 四足路线的差异

| 维度 | 本文 | 常见单步态 DRL | 参考 motion / 多策略蒸馏 |
|------|------|----------------|--------------------------|
| 步态数 | **8 + 在线切换** | 1 | 多但常需参考轨迹或分 gait 专训 |
| 感知 | **仅 interoceptive** | 各异 | 各异 |
| 切换逻辑 | **生物力学指标 πG** | 无 / 手工 | 速度查表或 human 调参 |
| 摆腿自适应 | **βL + SE + πL** | 隐式或缺失 | 依赖 retarget 质量 |
| 仿真 | **RaiSim** | IsaacGym 系为主 | — |

### 5) Methods 关键公式与参数（全文核对）

- **观测与状态空间：**
  - $\mathbf{s} = [\boldsymbol{\alpha} R_B^T, \mathbf{q}, \boldsymbol{\omega}_B, \dot{\mathbf{q}}, \mathbf{v}_B, z_B, \boldsymbol{\tau}, \mathbf{c}] \in \mathbb{R}^{50}$（SE 输入 $\boldsymbol{\sigma} = [\boldsymbol{\omega}_B, \dot{\mathbf{v}}_B, \mathbf{q}, \dot{\mathbf{q}}, \boldsymbol{\tau}, \mathbf{f}_{\mathrm{grf}}]$）。
  - $\boldsymbol{\beta}_L = [\mathbf{c}^{\mathrm{ref}}, \mathbf{p}_x^{\mathrm{ref}}, \mathbf{p}_y^{\mathrm{ref}}, \mathbf{p}_z^{\mathrm{ref}}] \in \mathbb{R}^{16}$（Raibert 启发式生成，相对名义足端限幅 $x:\,0.3\,\mathrm{m},\,y:\,0.2\,\mathrm{m},\,z:\,0.1\,\mathrm{m}$）；$\mathbf{o}_L = [\boldsymbol{\beta}_L, \mathbf{s}, \mathbf{v}_B^{\mathrm{cmd}}] \in \mathbb{R}^{69}$。
  - $\boldsymbol{\beta}_G = [\mathbf{c}^{\mathrm{ref}}, \mathbf{p}_z^{\mathrm{ref}}, \Omega_{\mathrm{stab}}, \kappa] \in \mathbb{R}^{10}$，其中 $\Omega_{\mathrm{stab}} = g/(h f^2)$；$\mathbf{o}_G = [\mathbf{s}, \boldsymbol{\beta}_G, \mathbf{v}_B^{\mathrm{cmd}}, \dot{\mathbf{v}}_B^{\mathrm{cmd}}, \Gamma_{t-1}^*] \in \mathbb{R}^{66}$。
- **BGS 任意步态对过渡参数：** 过渡步态周期数 $C = e^{-2\Omega}$（$\Omega \ge 2$ 时近乎瞬时切换）；每步过渡进度分辨率 $\delta = 1 + \Omega_{\mathrm{stab}} / \Omega_{\mathrm{stab}}^{\mathrm{next}}$（高 $\Omega_{\mathrm{stab}}$ 低频步态切向低 $\Omega_{\mathrm{stab}}$ 高频步态更急促，反之更平滑）。
- **控制器与网络：** Unitree A1（12-DOF）；PD 增益 $K_p = 25\,\mathrm{N\,m^{-1}}$、$K_d = 1\,\mathrm{N\,s\,m^{-1}}$；Methods 述 PD 1000 Hz、$\pi_L$ 500 Hz、$\pi_G$ 100 Hz。双策略均为 `[512, 256, 128]` MLP + LeakyReLU，PPO 训练 20,000 iterations（240 并行环境，100 Hz 训练频，batch 400 步，4 epochs / 4 mini-batches，GAE $\lambda=0.95$，$\gamma=0.99$，clip 0.2，lr $5\times 10^{-4}$，Adam，最小 std 0.2）；RTX 3090 训练 $\pi_L$ 约 6 h、$\pi_G$ 约 9 h。
- **奖励与 4 项生物力学指标：**
  - $r_L = -1.5 r_\eta + 15 r_{\mathbf{v}^{\mathrm{cmd}}} - 10 r_f - 5 r_{\mathrm{stab}}$，归一化函数 $\psi(x) = 1 - \tanh(x^2)$。
  - $\mathrm{CoT} = \frac{\sum_{i=1}^n \max(\tau_i \dot{q}_i + 0.3\tau_i^2, 0)}{m g |\mathbf{v}_B^{\mathrm{cmd}}|}$（$|\mathbf{v}_B^{\mathrm{cmd}}|>0$），$\tau_\% = \frac{1}{n}\|\boldsymbol{\tau}/\boldsymbol{\tau}_{\lim}\|_1$，$W_{\mathrm{ext}} = \sum_{i=0}^{t_{\mathrm{gait}}}(\Delta E_{k,i} - \Delta E_{p,i})$，$c_{\mathrm{avg}}^{\mathrm{err}} = |\mathbf{c}^{\mathrm{err}}|/4$。
  - $r_G = 0.4 r_u + \psi(\mathrm{CoT}) + \psi(\tau_\%) + \psi(c_{\mathrm{avg}}^{\mathrm{err}}) + \psi(W_{\mathrm{ext}})$，$r_u = r_{\mathbf{v}^{\mathrm{cmd}}} + r_{\mathrm{stand}} + r_{\mathrm{smooth}}$。

### 6) 附录（S1–S7）与局限要点

- **S1（Froude 分类）：** 区分 Froude-characterised locomotion（占动物日常运动 ~70–90%，无垂直地面速度分量，含本文 8 步态）与 Froude-free locomotion（~10–30%，含攀爬/跳跃/深蹲等非周期技能，是本文后续集成方向）。
- **S2（草地与平滑地面效率）：** 平滑低摩擦地面上 $\pi_G^{\mathrm{uni}}$ 相对固定 trot/run 的 CoT 分别降 **15% / 24%**；不平整草地分别降 **18% / 30%**，且避免了固定 trot 的失稳失败。
- **S3（外扰恢复）：** 腿部连续受扰时，$\pi_G^{\mathrm{uni}}$ 在数十至数百毫秒内由 trot 切至 pronk（0.24s）→ limp（0.35s）→ 恢复 trot（0.6–0.8s）。
- **S5/S7（步态表与域随机化）：** Table S2 给出 Trot/Run/Bound/Pronk/Amble/Limp(Unnatural)/Hop 的周期、占空比与相位偏置；Table S4 给出传感器噪声（$\omega_B, \dot{v}_B: 0.015\mathcal{N}(0,1)$；$q: 0.005\mathcal{N}(0,1)$；$\dot{q}: 0.15\mathcal{N}(0,1)$；$\tau, f_{\mathrm{grf}}: \mathcal{N}(0,1)$）、摩擦 $\mu_{\mathrm{fric}} \in [0.4, 1.0]$、基座质量偏置 $[-1, 3]\,\mathrm{kg}$ 与 $K_p/K_d \times [0.9, 1.1]$ 随机化范围。
- **局限与边界：** 纯本体感知无法主动规避大落差/深坑等 Froude-free 障碍；步态集与参考仍依赖 BGS 手工设计与 Raibert 启发式；仿真训练依赖闭源 RaiSim。

## 对 wiki 的映射

- 主沉淀：**[`wiki/entities/paper-learning-to-adapt-bio-inspired-quadruped-gait.md`](../../wiki/entities/paper-learning-to-adapt-bio-inspired-quadruped-gait.md)**
- 交叉：**[`wiki/concepts/gait-generation.md`](../../wiki/concepts/gait-generation.md)**（RL + 生物力学切换）、**[`wiki/tasks/locomotion.md`](../../wiki/tasks/locomotion.md)**、**[`wiki/entities/quadruped-robot.md`](../../wiki/entities/quadruped-robot.md)**
- 谱系：**[`wiki/entities/paper-walk-these-ways-quadruped-mob.md`](../../wiki/entities/paper-walk-these-ways-quadruped-mob.md)**（MoB 参数化多样行为 vs 本文 gait ID + BGS）

## 当前提炼状态

- [x] 摘要与三模块架构摘录
- [x] 8 步态与生物力学指标
- [x] 消融与实机要点
- [x] Methods 公式与 Supplementary S1–S7 全文核对
- [x] wiki 映射与代码入口
