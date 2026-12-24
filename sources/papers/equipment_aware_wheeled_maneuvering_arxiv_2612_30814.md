# Equipment-Aware Whole-Body Learning for Humanoid Maneuvering of Nonholonomic Wheeled Equipment（arXiv:2612.30814）

> 来源归档（paper）

- **标题：** Equipment-Aware Whole-Body Learning for Humanoid Maneuvering of Nonholonomic Wheeled Equipment
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2612.30814>（v1，2026-12-18，cs.RO；9 页、4 图、4 表）
- **HTML：** <https://arxiv.org/html/2612.30814v1>
- **PDF：** <https://arxiv.org/pdf/2612.30814v1>
- **DOI：** `https://doi.org/10.48550/arXiv.2612.30814`（arXiv 签发，DataCite 注册中）
- **作者：** Mingyu Wu, Xueyan Oh, U-Xuan Tan
- **机构：** 新加坡科技设计大学（Singapore University of Technology and Design, SUTD）
- **入库日期：** 2026-12-24
- **一句话说明：** 面向轮椅与工业平板推车等非完整约束轮式设备，提出设备感知全身强化学习框架：在仿真中通过单点地面接触椭球轮模与载荷比例库仑滚阻建立手把交互，仅以设备速度跟踪为奖励、非对称 PPO 训练，使 Unitree G1 无需设备运动反馈即可准确操控轮椅，并零样本迁移至工业推车。

## 核对范围与通读状态

- **核对范围：** 完整通读 arXiv v1 HTML 全文（Note to Practitioners、Sec. I–IX、式 (1)–(5)、表 I–IV、图 1–4 图注与参考文献 [1]–[40]），并核查 arXiv 摘要页元数据（提交历史 `[v1] Fri, 18 Dec 2026 14:03:51 UTC`）及 `2612.30814v1.pdf` 内嵌 URI 列表；该版本无附录或补充材料。同时逐一打开检索命中的疑似项目页核验（见下「开源状态」）。
- **通读：** 已完成

## 开源状态

- **结论：未开源（截至 2026-12-24 未见官方项目页、代码仓库或 Weights，论文也无 "code will be released" 声明）。**
- arXiv HTML 全文仅引用外部库 `https://github.com/google-deepmind/mujoco_warp`（Ref [38]）与 Unitree G1 产品页 `https://www.unitree.com/g1`（Ref [34]）；PDF 元数据与正文中均无本项目代码/项目页 URL。
- GitHub API 检索 `2612.30814` 与 `equipment-aware humanoid` 均返回 0 条结果。
- 检索核验排除项（同名/误关联，切勿误写为本文项目页）：
  - `https://exodyn-robot.github.io/` 实为另一篇论文 *Hyper-Dynamic Robot Manipulation*（Zhenyang Feng 等，UC Irvine，arXiv:2612.29536）。
  - `https://rdu-agent.github.io` 实为另一项工作 *Robot Design-and-Use Agent (RDUA)*。

## 核心摘录（均出自论文 v1，括号内为章节 / 式 / 表号）

1. **问题与动机（Sec. I, III-A）：** 医院与工厂广泛使用双固定后轮 + 双万向脚轮 + 后方推把的非完整约束设备（轮椅、平板推车）。在设备坐标系 $\mathcal{F}_C$（原点 $O_c$ 位于后轴中点 $A$ 前方 $d$ 处）下，无侧滑约束给出 $v_A = v - rd = 0 \Rightarrow v = rd$（式 1）。转向需围绕 $A$ 施加偏航力矩：外侧手掌推、内侧弯曲手指拉，同时推把位于轴后 $\ell$ 处、原地转向时以 $-r\ell$ 横移，人形机器人必须随把手横移迈步。仅跟踪机器人自身速度无法确保设备航向与转向精度。
2. **机器人、观测与任务边界（Sec. III-B, III-C）：** 机器人为 29 个位置控制身体关节 + 双灵巧手的 Unitree G1。每只手以勾握（hook grasp）抓把：手掌承推、弯曲手指承拉。策略输入为机器人本体感知（骨盆 IMU、关节状态、上一动作）、设备目标速度 $(u^{\mathrm{cmd}}, r^{\mathrm{cmd}})$、正运动学推算的沿把位置、配置手距、手指闭合度及两个操作员标志（grip、hand side）；**不含**设备位姿/速度、载荷、轮模参数或手—把接触力。评测范围：$u \in [-0.3, 0.5]$ m/s，$r \in [-0.5, 0.5]$ rad/s（含原地转向）；仿真载荷 0–150 kg、真机 0–40 kg；均为空载设备（无人乘坐）及水平地面（未训练或评测台阶与门槛）。
3. **手—把摩擦接触建模（Sec. IV-A）：** 仿真不加固定附着或预设滑动规则，依靠摩擦接触、几何形状与手指力矩上限自然允许滑脱。25 mm 推把的仿真抓握台架测得保持上限：推力 $\ge 400$ N（测试上限）、拉力 160 N、绕把轴力矩 0.5 N·m。随机化手—把摩擦 $\mu \in [0.5, 1.2]$、把径 15–35 mm 与手指力矩上限。支持两种闭合方式：*learned grasp closure*（策略输出闭合速率，限幅 $1.2\ \mathrm{s}^{-1}$，裁剪至 $[0,1]$）与 *fixed grasp closure*（手指命令恒定闭合，仍可能滑脱）。
4. **轮—地接触与滚阻模型（Sec. IV-B，式 2）：**
   - **接触几何：** 标准刚体圆柱在 MuJoCo 平面上产生两个离散轮缘接触点；偏航时两点滚动方向速度不同，可能反向滑动形成阻碍偏航的摩擦偶力矩。本文改用薄椭球体（thin ellipsoid）表示各轮与万向脚轮，实现**单点地面接触**，消除双点反向偶力矩（但忽略真实轮胎接地印迹的扭转搓擦）。
   - **滚动阻力：** 采用与静轮载 $W_i$ 成正比的库仑滚阻 $\tau_{\mathrm{rr},i} = C_{\mathrm{rr}} W_i R_i$（式 2），叠加每轮 $0.5\ \mathrm{N\cdot s/m}$ 轴承粘性项；$C_{\mathrm{rr}} \sim U(0.008, 0.03)$，标称值 0.015。对比基线使用与速度成正比、与载荷无关的关节阻尼；在 0.4 m/s 下该阻尼等于空轮椅标称 $C_{\mathrm{rr}}W$ 的 3.85 倍、150 kg 载荷下的 0.33 倍（空车偏重、重载偏轻）。
5. **非对称 PPO 与训练配置（Sec. IV-C, IV-D，式 3–4）：**
   - Actor 输入 5 帧 × 108 维；Critic 采用非对称特权信息（骨盆速度、手接触力、设备位姿与速度、载荷等），输入 5 帧 × 144 维。网络均为 512–256–128 ELU MLP。
   - 动作 31 维（29 关节位置偏移 PD 目标 + 2 闭合速率），50 Hz。
   - **仿真栈：** MuJoCo Warp（4096 并行环境，每轮每环境 24 步）GPU 训练；CPU MuJoCo 评测。
   - **世界分布：** 30% 为轮椅（后轮半径 0.25–0.31 m，载荷 0–80 kg），其余为通用平板车/平台（后轮半径 0.08–0.31 m）；载荷 0–150 kg 偏向轻载（中位数约 50 kg），非轮椅世界中 15% 为 80–150 kg 重载转向世界。
   - **设备速度奖励：** $R_{\mathrm{lin}} = 1.5\exp(-(e_u^2+v^2)/\sigma_u^2) - 0.5(|e_u|+|v|)$（式 3），$R_{\mathrm{ang}} = 1.8\exp(-e_r^2/\sigma_r^2) - 0.2|e_r|$（式 4），$\sigma_u = 0.25$ m/s、$\sigma_r = 0.25$ rad/s；共 35 个活跃奖励项。作者指出在 $O_c$ 处惩罚侧速 $v$ 也可能惩罚正确转向（因式 1 耦合 $v=rd$）。
   - **随机化与三阶段课程：** 足地摩擦 0.4–1.0、轮摩擦 0.5–1.4、执行器延迟 0–5 个 4 ms 物理步、外力推扰；含无车行走、单手推、被强制松手后重抓。单回合最长 20 s。总计 36k 迭代（0–20k 基础、20k–28k 固定低学习率与策略噪声退火、28k–36k 扰动阶段含 1 策略步动作延迟、小指令与水平地面等效坡度力）。每组配置 3 个随机种子；硬件评测在比较前锁定第一对 36k 匹配种子。
6. **部署安全与运动学前馈基线（Sec. V-A，式 5）：**
   - 真机由操作员初始化抓握，独立模块保持手指闭合；轮椅手距输入 0.42 m、推车 0.48 m，50 Hz；线/角加速度限幅（加速 0.20 m/s² / 0.40 rad/s²，减速 0.40 m/s² / 0.60 rad/s²）；双学习策略共用 grip 确认、指令超时、手滑保持、锁存急停。
   - 外部基线（Unitree 厂商控制器、开源 FALCON）配合运动学前馈（FF）：$(v_x^b, v_y^b, \omega^b) = (v^e - \omega^e y_P, -\omega^e L, \omega^e)$（式 5）。真机 FALCON + FF 使用垂直握把绑带且未启用手滑保持。
7. **仿真结果（Sec. VI，表 I–II，48 种双手条件 = 2 平台 × 4 载荷 {0, 40, 80, 150 kg} × 6 机动，每条件 2 种子 × 48 开局）：**
   - **控制器对比（表 I，主阈值 SR: 线/角 MAE < 0.10，宽松 0.15）：** Unitree 厂商 0.175 m/s / 0.312 rad/s / $E_r$ 1.003 / SR(0.10) 1.9% / SR(0.15) 6.5%；Unitree + FF 0.176 / 0.260 / 0.810 / 1.8% / 7.6%；FALCON 0.152 / 0.303 / 0.911 / 3.5% / 6.2%；FALCON + FF 0.148 / 0.177 / 0.433 / 7.0% / 18.7%；**Proposed (36k, fixed closure) 0.063 / 0.062 / 0.140 / 70.0% / 87.5%**。
   - **轮模消融（表 II）：** 20k（learned closure）：Cylinder+Viscous SR(0.10) 22.1%、$E_r$ 0.365 → Cylinder+Load-prop 29.5%、0.309 → Single-contact+Viscous 45.5%、0.224 → Single-contact+Load-prop **54.6%、0.159**；36k（fixed closure）：Cylinder+Viscous 50.5%、0.202 → Single-contact+Load-prop **70.0%、0.140**（优势在宽松阈值下从 19.5 个百分点收窄到 11.3 个百分点）。
8. **真机轮椅评测（Sec. VII-A/B，表 III，实心胎轮椅空重 21.5 kg、改装 22 mm 推把高 0.92 m；0/20/40 kg × 5 机动 × 5 次 = 75 次/法，共 225 次；iPhone Air phyphox 100 Hz 陀螺仪测偏航角速度，头部 Livox MID-360 估前向稳态速度）：**
   - 全部载荷平均（直行目标 0.30 m/s 持续 13 s）：FALCON + FF $|\Delta\theta|$ **72.4°**、速度 0.156 m/s、$E_r$ 0.304（40 kg 下仅达目标速度 28%、右弧偏航率 22%）；Cylinder-trained 33.6°、0.317 m/s、0.286（左弧持续过转，比率 1.61–1.67）；**Proposed 5.9°、0.285 m/s、0.069**（$|\Delta\theta|$ 较 FALCON+FF 降 91.9%、较 Cylinder 降 82.5%；$E_r$ 较 FALCON+FF 降 77.4%、较 Cylinder 降 75.9%）。
9. **零样本跨设备迁移与 Nav2 初步演示（Sec. VII-C，表 IV，图 4）：**
   - **工业平板推车（未微调，仅改手距为 0.48 m，0/40 kg 共 100 次试验）：** 转弯误差 $E_r$ 从 Cylinder-trained 的 0.266 降至 Proposed 的 **0.066**（约降 75%；0 kg: 0.284→0.058，40 kg: 0.249→0.074），左弧过转消失（1.64→1.05，1.54→0.88）。但**直行漂移因设备和载荷而异**：0 kg 上 Proposed $|\Delta\theta|$ 5.9° 优于 Cylinder 23.1°，而在 **40 kg 上 Proposed 反而达到 −27.3±2.6°（高于 Cylinder 的 +13.8±3.7°）**，不过晃动 Sway 仍更低（0.65° vs 0.78°）。
   - **ROS 2 Nav2 集成演示：** 预建 SLAM 地图 + 机载定位，Nav2 直接输出设备速度指令驱动 Proposed 策略（不改观测接口），载重 20 kg 轮椅完成约 **18.6 m** 弯道与直道走廊航行并停于目标点附近。

## 局限与未验证之处（作者自述与读者判断分开）

- **作者自述：** 硬件对比仅用一对匹配训练种子、水平地面、无人乘坐设备、操作员初始化抓握与脚本化速度指令；未训练或评测台阶与门槛；单点椭球轮模忽略真实轮胎接地印迹的扭转搓擦（Sec. IV-B）；未包含自主抓握获取与避障（Sec. IX）。
- **读者判断：** ① 36k 硬件对比同时改变了接触几何与滚阻定律，未在真机单独分离两因素（仅在 20k 仿真中做了全因子消融）；② 20k 与 36k 预算还同时改变了抓握闭合方式（learned vs fixed closure），不可直接按训练步数线性对比；③ 真机 FALCON+FF 采用其自身控制栈、垂直握把绑带且未启用手滑保持，属于管线级对比而非单策略受控消融；④ 40 kg 工业推车直行上 Proposed 出现 −27.3° 明显偏航漂移，说明转向收益可零样本迁移，但直行零偏仍对车体/载荷敏感；⑤ 论文未披露完整 35 项奖励权重、PPO 超参表、网络初始化与训练算力/耗时，且截至入库日无开源代码。

## 对 wiki 的映射

- [paper-equipment-aware-wheeled-maneuvering](../../wiki/entities/paper-equipment-aware-wheeled-maneuvering.md)
