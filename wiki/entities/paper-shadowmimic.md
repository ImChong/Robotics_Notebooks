---
type: entity
project_id: shadowmimic
arxiv: "2612.29589"
paper_url: https://arxiv.org/html/2612.29589v2
code: https://github.com/PoirotJin/ShadowMimic
venue: arXiv
tags: [paper, humanoid, motion-tracking, sim2real, system-identification, casia, ucas, bit]
status: complete
updated: 2027-01-01
summary: "用同一冻结本体动力学预测器做在线时延补偿和离线执行器辨识；官方 MIT 源码已开源（权重与外部资产需另备）；补偿关节响应不等于识别地面摩擦。"
original:
  - ../../sources/papers/shadowmimic_arxiv_2612_29589.md
sources:
  - ../../sources/papers/shadowmimic_arxiv_2612_29589.md
  - ../../sources/repos/shadowmimic.md
related:
  - ../methods/joint-actuator-parameter-identification.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/actuator-network.md
  - ./paper-wmsysid.md
---

# ShadowMimic：用冻结本体动力学做动作跟踪与硬件适应｜ShadowMimic: Structured Adaptation of Humanoid Motion Trackers via a Frozen Proprioceptive Predictor

## 一句话定义

把名义机体的短时关节响应学成一个冻结的 44 维本体动力学预测器 $F_0$：运行中用它以 50 Hz 在线补偿执行延迟，维护时用短段机载日志无 rollout 辨识 147 个名义系数（135 个受数据约束）的等效执行器映射，再回仿真做 1-bit 组别条件离线重训。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IMU | Inertial Measurement Unit | 提供角速度与投影重力所需的机载惯性观测 |
| PD | Proportional–Derivative | 500 Hz 关节位置伺服；方法在相对弹簧偏转 $\delta u_t = u_t - q_t$ 上统一控制与辨识坐标 |
| R2S | Real-to-Sim | 将真机日志辨识出的等效执行器映射注入仿真以离线重训策略 |
| R-SHAC | Residual Short-Horizon Actor-Critic | 在短时世界模型想象中训练策略，并向 critic 显式注入 113 维跟踪残差特征 |
| MPKPE | Mean Per-Keypoint Position Error | 衡量身体关键部位跟踪位置误差的指标（单位 cm） |
| OOF | Out-of-Family | 超出结构化执行器参数族的失配测试工况（力矩滞后、齿轮背隙、负载、低摩擦） |

## 为什么重要

执行命令晚到、腿部响应变弱和鞋底打滑，都会让机器人跟不上参考动作，但处理方式和可修复边界完全不同。本文最有价值的实验证据是：**把一步预测误差拟合得更小，不等于闭环动作更容易完成**；在结构化低维执行器映射与高自由度残差 MLP 之间，判定哪种近似适合拿来做 R2S 后训练，不能只看一步 RMSE。

## 核心信息

| 项 | 内容 |
|---|---|
| 原文 | [arXiv:2612.29589v2](https://arxiv.org/abs/2612.29589v2) · [PDF](https://arxiv.org/pdf/2612.29589v2) · [HTML](https://arxiv.org/html/2612.29589v2)，2026-12-17 初稿 / 12-21 v2（修订后投稿 IEEE RA-L，并非录用） |
| 作者 | Fangcheng Jin、Yuqi Wang、Xiaoze Yuan、Guodong Yang、Zhengtao Zhang、En Li、Xinran Yu、Hongzheng Sun、Xiaolong Hui、Tianbo Yang、Boqian Liu |
| 机构 | 中国科学院自动化研究所、中国科学院大学人工智能学院、北京中科慧灵机器人技术有限公司、北京理工大学 |
| 代码与开放状态 | [PoirotJin/ShadowMimic](https://github.com/PoirotJin/ShadowMimic)（MIT，核查提交 `c64ceb3`（2027-01-01 复查未变））：**部分开源（完整源码与测试已公开，权重与外部资产未随仓发布）**，附 `g1_demo.mp4` 演示视频；详见[官方源码归档](../../sources/repos/shadowmimic.md) |
| 验证平台 | mjlab / MuJoCo-Warp、独立 CPU MuJoCo、Unitree G1（21 个受控关节）；第二款定制 21-DoF 人形需按本体重训（未公开代码或视频入口） |

## 核心原理

1. **Stage I：无参考四模态 $\mathrm{SE}(3)$ 世界模型与 R-SHAC 名义跟踪器。** 训练期世界模型 $F_\xi$ 不读运动参考，使用 55 维朝向不变状态 $s_t^{\mathrm{inv}}$、相对 PD 偏转 $\delta u_t$、上一拍指令偏转、仿真 PD 力矩估计与 47 维物理上下文 $c_t^{\mathrm{phys}}$，按左右脚四种接触组合预测切空间增量并经可微解析正运动学（`FastFK`）重构 9 个关键刚体，在 $K_{\mathrm{wm}}=16$ 步自回归与 50% 矢状面镜像下训练。部署策略 $\pi_0$（`CleanResidualActor`）不接触特权状态，读取 104 维步特征、8 帧因果 Conv1D 本体历史与 10 个跨度 0.02–1.0 s 的未来参考词元，经有界参考前馈跳跃输出 21 维归一化动作，由双集成 `TerminalValueCritic` 叠加 113 维显式误差向量以 R-SHAC（$H=16, \lambda_a=0.95$）优化。
2. **Stage II：冻结 44 维预测器 $F_0$ 与 50 Hz 在线延迟补偿。** 冻结 Stage I 的 EMA 策略 $\pi_0$，在名义仿真加随机抖动轨迹上独立拟合紧凑的 44 维本体预测器 $F_0$（`ProprioceptiveWorldModelSlice`，含状态条件阻抗项 $A(y_t)d$ 与 $S^2$ 重力投影）并永久冻结。在线执行时，$F_0$ 读取当前本体切片、前 3 帧历史与相对 PD 偏转，计算带死区（$\epsilon=0.008$）的新息 $e_t^{\mathrm{id}}$ 与 2 步 Smith 前瞻预测，由 256 维 GRU（`DualResidualCompensator`）配合抗饱和标量输出有界目标角修正（$\Delta_{\max}=0.35\text{ rad}$），20 ms 周期运行、不做在线权重更新。
3. **Stage III：复用冻结 $F_0$ 的无 rollout 盲辨识与 1-bit 组别条件 R2S。** 利用短段 50 Hz 机载日志 $\{(y_t, u_t^{\mathrm{cmd}}, y_{t+1})\}$，先在 $\ell \in \{0,1,2,3\}$ 拍内做延迟扫描（加权 MSE 改善 $\ge 8\%$ 才接受非零延迟），再固定 $F_0$ 用 220 步 Adam（$L_8$ 软裁剪 + 名义二次先验 $\lambda_p=10^{-4}$）拟合 21 关节共 147 个结构化等效执行器参数（有效增益 $\alpha_j$、静态偏置 $\beta_j$、附加阻尼 $\Delta b_j^{\mathrm{d}}$、库仑阻力 $c_j$、死区 $b_j$、反电动势速降 $\kappa_j$ 与偏转上限缩放 $\rho_j$）。辨识过程不滚动仿真器（GPU 约 0.7 s）；v2 §II-D 澄清四个缺失踝角速度通道零填充，导致阻尼、库仑阻力和速降各 4 个系数的前向数据梯度恒为零，名义先验保持其为零：$147-12=135$ 个数据活跃系数（保留 147 个接口字段，不代表其余 135 个均可唯一辨识）。随后把辨识配置叠加 $\pm 8\%$ 安全带注入仿真、混入 30% 名义域并在训练期向 $F_\xi$ 与 critic 注入 1-bit 组别位 $b_{\mathrm{coh}} \in \{0,1\}$，离线续训 +500 次更新（约 20 min），部署侧 actor 接口保持不变。

论文式（2）的 44 维 $y_t$ 是 **$F_0$ 所用传感器切片**，而非策略全部输入；结合源码 `physmimic/mjlab_adapter.py` 中的 `G1_21_JOINT_NAMES`，完整通道对应如下：

| 零基索引 | 信号与缩放 | 源码对应说明 |
|---|---|---|
| 0–2 | $0.25\,\omega_t$ | 机体系 IMU 角速度 |
| 3–5 | $g_t = -R_t^\top e_z$ | 机体系单位投影重力（$S^2$） |
| 6–26 | $q_t - q_{\mathrm{def}}$ | 21 关节相对默认姿态角：0–5 左腿（`hip_pitch/roll/yaw`、`knee`、`ankle_pitch/roll`）、6–11 右腿（同序）、12 腰部（`waist_yaw_joint`）、13–16 左臂、17–20 右臂 |
| 27–43 | $0.05\,\dot{q}_{t,\mathcal{V}}$ | 17 维关节速度，排除 4 个噪声较大的并联踝速度通道（关节索引 4、5、10、11） |

## 流程总览

依据论文图 1 与 §II-A–D，展示 Stage I、II、III 共享 44 维本体切片与冻结 $F_0$ 的双时间尺度架构：

```mermaid
flowchart TD
  A["仿真特权状态、物理上下文与接触"] --> B["四模态 SE(3) 世界模型 F_xi 与 R-SHAC"]
  B --> N["冻结名义策略 pi_0"]
  C["名义加抖动仿真轨迹"] --> D["独立拟合并永久冻结 44 维预测器 F_0"]
  E["机载本体观测与参考动作"] --> N
  N --> F["名义关节目标 u_0"]
  D --> G["死区新息 e_id 与 2 步 Smith 前瞻"]
  F --> G
  G --> H["256 维 GRU 有界修正 delta_u"]
  H --> I["50 Hz 限幅后下发目标 u_cmd"]
  J["短段 50 Hz 机载命令与本体日志"] --> K["无 rollout 盲辨识：滞后扫描 + 220 步 Adam 拟合 135 个数据活跃系数"]
  D --> K
  K --> L["注入等效执行器配置 + 30% 名义域 + 1-bit 组别位"]
  L --> M["离线 R-SHAC 续训 (+500 次更新) 与 Sim2Sim 回归"]
```

## 源码运行时序图

对齐官方代码仓 [`PoirotJin/ShadowMimic`](../../sources/repos/shadowmimic.md)（提交 `c64ceb3`）的实际入口脚本与核心模块，描绘从 Stage I 训练、Stage II 校准补偿、Stage III 日志盲辨识与 R2S 重训到 ONNX/CPU MuJoCo 推理验证的可执行调用链：

```mermaid
sequenceDiagram
  autonumber
  participant S1CLI as scripts/train_physmimic.py
  participant Trainer as PhysMimicTrainer
  participant Env as MJLabPhysMimicAdapter / Real2SimPlantAdapter
  participant S2CLI as scripts/train_stage2_compensator.py
  participant S2Tr as Stage2CompensatorTrainer
  participant DiagCLI as scripts/diagnose_stage2_log.py
  participant F0 as ProprioceptiveWorldModelSlice (F_0)
  participant Deploy as scripts/export_onnx_and_sim2sim.py / g1_deploy_inference.py

  S1CLI->>Env: build() 构造 MJLab 或 MockMjlabAdapter
  S1CLI->>Trainer: train() 交替执行 collect_rollouts 与 R-SHAC 更新
  Trainer->>Env: step() 采样并输出 ckpt / final.pt
  S2CLI->>S2Tr: load_frozen_stage1_policy() 冻结 pi_0
  S2Tr->>F0: calibrate_f0() 抖动轨迹拟合 44 维 F_0 后永久冻结
  S2Tr->>Env: train_compensator() 在 PlantMismatchWrapper 下训练 GRU 并保存 stage2_final.pt
  DiagCLI->>F0: diagnose_motor_aging() 扫描延迟并反传拟合 21 关节 7 参数
  DiagCLI-->>S1CLI: profile_from_diagnosis() 导出 RealMotorProfile JSON
  S1CLI->>Env: 用 Real2SimPlantAdapter 包装仿真器并注入 30% 名义域与 1-bit 组别位
  S1CLI->>Trainer: load_checkpoint() + reset_cohort_norm_stats() + enable_r2s_anchor() 后离线续训
  Deploy->>Deploy: export_onnx() 导出 Actor/Stage2 ONNX 并跑 CPU MuJoCo Sim2Sim 与 SoftEStopGuard 校验
```

关键复现路径：纯 CPU 冒烟可直接对 `train_physmimic.py`、`train_stage2_compensator.py`、`diagnose_stage2_log.py` 传入 `--mock` 或运行 `pytest tests/`；完整 GPU 训练与 Sim2Sim 需外部提供 G1 MJCF、动作集与 `SuperMimic`/`mjlab` 路径（`run_real_stage3_diagnosis.py` 另支持直接读取真机 50 Hz `.npz` 遥测日志做 70/30 留出诊断）。

## 评测结果

| 原文条件 | 结果与边界 |
|---|---|
| Stage I 零特权基准（表 I，3 种子 AMASS `test300` / OOD） | ShadowMimic (6k) `test300` 完成率 95.4%、回报 0.868、MPKPE 3.38 cm、接触 F1 0.871、限位违例 0.27%（相对延迟匹配 Blink+Delay 违例减半以上），完成率低于 BlinkMimic 的 95.8%（不应称绝对最高），且在 LAFAN1-GMR（回报 0.45 / F1 0.65）与 MoMask-500（0.67 / 0.59）上领先全部 5 个重实现基线。 |
| 仿真注入 40 ms / 60 ms 延迟（§III-A） | 40 ms 延迟下 Stage I 完成率 88.9%、延迟匹配 Blink+Delay 81.1%，Stage I+II 为 92.7% ± 0.6%（名义工况静默仅 0.20° rms）；60 ms OOD 延迟下去掉 $F_0$ 会掉 6.5 pp（69.2% → 62.7% ± 2.6%）。但持续严重失配（如严重力矩滞后或右腿磨损）下在线补偿几乎无效。 |
| 仿真右腿老化与胸载代理对比（表 II，图 2） | `aged_asym_right_leg` 上 MLP-256 一步误差最低（17.6 mrad vs 结构化式 (9) 19.5 mrad），但闭环完成率仅 50.7% 对 72.0%（`Untouched-236` 35.6% 对 61.4%）；有界 MLP 仍远落后（紧逐关节 48.0%，0.5 rad 39.0%）；MLP-256 对照为单种子，式 (9) 72.0% 为三种子均值（种子 42 为 73.0%）。15 kg 胸载上 21 参数 Gain-Only 反超式 (9)（85.6% vs 81.4%，Untouched-236 为 80.1% vs 71.2%），说明最佳代理依赖失配结构。 |
| 六植物 OOF 恢复边界（表 III） | 严重/轻度力矩滞后与右腿背隙恢复 93%–100% 完成率缺口与 88%–98% 滑移缺口；13 kg 右腿负载与 15 kg 胸载+质心前移分别恢复 97% / 81% 完成率缺口，但胸载仅恢复 22% 支撑滑移缺口；0.15× 低摩擦 86.0% → 85.7%（95% CI 覆盖零，无可测改善）。 |
| 1-bit 组别位消融（表 IV，3 种子 Mix-30%） | 无组别位 34.9% ± 4.7%、仅 Critic 37.1% ± 1.9%、仅 WM 62.6% ± 1.3%（贡献联合 +34.1 pp 增益的 81.2%，另有 +4.2 pp 交互项）、WM+Critic 69.0% ± 1.2%（名义 SR 保持 95.2%），验证了混合域动力学梯度冲突主要出在世界模型侧。 |
| 同预算特异性控制（图 3b，v2 新增） | 固定名义策略、+500 次更新、±8% DR、30% 名义域和 1-bit 条件，正确辨识 69.0% ± 1.2%，名义映射额外重训 14.1%、左右腿互换 25.9%、等幅关节随机置换 37.7%；四者名义完成率均 95.2–96.0%。正确映射比随机置换多 31.3 pp，证据支持局部日志信息而不只是增加训练量。 |
| G1 实机前胸 4.5 kg 铜块（表 V） | 用与踢腿不重合的 36.7 s 舞蹈与站立日志盲辨识；保护条件下定点回旋踢由名义 Stage I 3/4 升至 `F0+Mix-30%+1-bit` 4/4（Gain-Only 0/2 触发安全停机、纯 Eq.(9) 2/4），同一权重卸载后 5/5。负重行走此前触发位姿饱和停机，未证明适应后负重行走可用。 |
| G1 实机 0.60 $K_p$ 右腿软件降增益（表 V） | 4 组交替 AB 试验（电机温度 47–55 °C）：原策略 2/4，Stage III R2S 4/4；共同前 156 帧关节 RMSE 由 0.301 降至 0.240 rad（−20.3%），峰值倾角误差由 44.5° 降至 28.7°。四对共同前缀关节 RMSE 都降低，范围 [0.283,0.311] 与 [0.225,0.254] rad 无重叠；双侧符号检验 $p=2/2^4=0.125$，仅方向一致，不具常用阈值下的统计显著性；固定 A→B 顺序未排除热效应。此为受控软件降增益，不等同长期自然磨损寿命验证。 |

## 与其他工作对比

- **与 [WMsysID](paper-wmsysid.md)：** WMsysID 用域随机化条件世界模型拟合显式物理参数及不确定度，支持离线收窄 DR 区间或在线卡尔曼滤波输入条件策略；ShadowMimic 明确把 50 Hz 有界时延补偿（Stage II）与离线等效执行器辨识重训（Stage III）分开，且不改变部署期 actor 输入维度。二者硬件与评测协议不同，不能直接按指标横向排序。
- **与 [执行器网络](../methods/actuator-network.md)：** 经典 ActuatorNet 或 ASAP 类残差网络用高自由度神经残差拟合动作/力矩映射；本文同日志受控对照（表 II）证明，至少在所测两种仿真失配下，一步误差更低的 MLP 反而闭环完成率更低，低维结构化物理代理在策略外推时更稳健。
- **与 [SHADOW](paper-shadow-humanoid-control.md)：** SHADOW 研究平地参考跨地形跟踪与接触梯度控制；ShadowMimic 聚焦机载本体响应预测、执行延迟与硬件失配适应，二者是独立研究。

## 结论

**把 ShadowMimic 读成两种维护频率的协同：运行中用冻结 $F_0$ 补短时延迟，离线用同一 $F_0$ 做结构化等效辨识并重训策略。**

1. **辨识耗时不等于恢复上线时间** — 0.7 s 只是 GPU 上 220 步 Adam 的辨识计算时间，后续离线 R2S 重训另需约 20 min，且须完成 Sim2Sim 与安全回归验收。
2. **一步预测误差不能代替闭环控制效用** — 残差 MLP 一步 RMSE 更低却在策略更新后外推失稳；$H=16$ 开环滚动排序在执行器老化上有效（$\rho_S=-0.943$），在胸载等结构失配上仍不可靠（$\rho_S=+0.486$），须以留出闭环验证定夺。
3. **等效参数不等于物理真值** — 胸载会被吸收到腿/腰等效增益与偏置中，能抬高姿态完成率却难以消除未建模质量与接触约束导致的支撑滑移（$\rho_{\mathrm{slip}}=22\%$）。
4. **混合重训必须解除世界模型组别歧义** — 仅在训练期给 $F_\xi$ 与 critic 补 1-bit 组别位即可避免名义/退化域混合时动态梯度相互抵消，同时保持单权重兼容健康与退化工况。
5. **验收须并行盯住健康回归与接触质量** — 除目标工况成功率外，还需记录未加载回归、保护停机次数、共同前缀误差与支撑滑移；低摩擦地面问题无法靠关节执行器辨识解决。

## 工程实践

- **日志与时钟解耦：** 接入机器人 SDK 时分开记录控制时钟、命令发送时刻、编码器与 IMU 时间戳，并保存限幅后的实际下发值；论文建模的内层 PD 为 500 Hz、Unitree G1 机载 Jetson Orin 策略推理为 50 Hz（FP32 CUDA Graph 中位 5.0–5.3 ms，Stage I+II 为 7.6–7.8 ms）、独立 CycloneDDS 软安全监控为 200 Hz，三者并非同一节拍。
- **组别归一化防炸裂：** 源码 `PhysMimicTrainer.reset_cohort_norm_stats()` 提示，从无 DR 的 Stage I checkpoint 恢复并首次启用 1-bit 组别位时，原 `RunningNorm` 对应通道方差为 0，必须重置均值/方差（0.5 / 0.25）才能避免 $1/\sqrt{\epsilon}$ 级激活爆炸。
- **开源脚本使用注意：** CPU 端可先跑 `pytest tests/` 或加 `--mock` 跑通 Stage I/II/III 冒烟；注意 `README.md` Quickstart 中写了 `--mjcf` 与 `--out_dir`，而 `scripts/train_physmimic.py` 和 `scripts/train_stage2_compensator.py` 实际参数名为 `--mjcf_path` 与 `--out`。ONNX 导出与独立纯 CPU MuJoCo 校验见 `scripts/export_onnx_and_sim2sim.py`（论文报告最大动作偏差 $1.4\times 10^{-6}$），站立起步与 50/500 Hz 纯阻尼（$K_p=0$）Soft E-Stop 验证见 `scripts/g1_deploy_inference.py`。

## v2 工程核对与证据口径

- v2 附录表 VI、式 (9)/(10) 与 `expand_dq_from_y()`、`diagnose_motor_aging()` 源码一致：在仅有 17 个速度通道的日志中，速度相关参数不能仅靠先验声称识别了真实电机特性。位置与已缩放速度误差权重为 1 和 0.0016；换算到原始速度平方的权重为 $4\times10^{-6}$，损失由位置主导。
- v2 表 II 同日志匹配预算下的 Open-loop CMA-ES 需要仿真 rollout（66.0%），含特权 root reset 的 MS-CMA-ES 达 86.3%，不能用于机载无动捕日志；PPO-FT+Mix+1b 用 3 倍仿真步数，完成率 72.0% 但关键点误差与限位违例更高。混合训练不是无需仿真训练。
- v2 §III-E 明确试验计入所有启动回合，保护绳保持松弛；触发保护监控或绳索承载均判失败。作者的 4.5 kg 胸载试验仅证实定点踢腿与卸载回归，负重行走仍未证明；200 Hz 软件纯阻尼保护与硬件急停分开。
- 本次独立复算 v2 表 III 六工况 signed gap、表 IV 因子增益、四对符号检验和 RMSE 相对下降；实现式 (9)/(10) 的纯数值零速敏感性 fixture，32 份 Python 源文件 AST 解析通过。未取得原始试验日志或训练 checkpoint，环境缺 PyTorch，未运行官方单测或真机。

## 局限与风险

- **开源与复现边界（2027-01-01 复查上游仍为 c64ceb3）：** 官方仓库 [PoirotJin/ShadowMimic](https://github.com/PoirotJin/ShadowMimic) 以 MIT 许可公开了 Stage I/II/III 完整训练、盲辨识、OOF 基准、ONNX/Sim2Sim 与单元测试源码及 `g1_demo.mp4` 演示视频，但**未随仓发布**预训练权重（`s1_v6_s42.pt` 等）、外部 AMASS/LAFAN1/MoMask 动作数据、G1 MJCF、外部 `SuperMimic`/`mjlab` 代码，以及实机 Jetson Orin CycloneDDS 200 Hz 部署脚本与真机 `.npz` 日志（仓内 `g1_deploy_inference.py` 面向纯 CPU MuJoCo + ONNX 验证）。
- **物理泛化边界：** 执行器空间辨识在低摩擦地面上无可测恢复，在重型躯干负载下对支撑滑移恢复有限；$H=16$ 开环筛选在惯量失配下排序失真。
- **真机与消融样本边界：** 实机负重试验仅覆盖单台 Unitree G1 的少量定点回旋踢（负重行走曾触发保护停止），软件 0.60 $K_p$ 降增益不能替代自然机械磨损验证；Stage I 架构消融为单种子，第二款 21-DoF 人形本体的重训实现与补充视频未提供公开入口。

## 关联页面

- [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [执行器网络](../methods/actuator-network.md)
- [WMsysID](paper-wmsysid.md)
- [Sim2Real 纵深路线](../../roadmap/depth-sim2real.md)（Stage 5：真机适应与维护）
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)（Stage 4：无 rollout 日志辨识与 R2S 回训）
- [BFM 纵深路线](../../roadmap/depth-bfm.md)（Stage 4：全身跟踪器的硬件适配）

## 参考来源

- [ShadowMimic 原文归档](../../sources/papers/shadowmimic_arxiv_2612_29589.md)
- [ShadowMimic 官方源码归档](../../sources/repos/shadowmimic.md)

## 推荐继续阅读

- [论文 §II–IV（arXiv HTML）](https://arxiv.org/html/2612.29589v2#S2)：对照观测/控制接口、表 II 的代理预测与闭环排序、图 3b 特异性对照及表 V 的真机完成口径。
- [PoirotJin/ShadowMimic 官方代码库](https://github.com/PoirotJin/ShadowMimic)：对照 `physmimic/stage2_compensator.py`（`diagnose_motor_aging`）、`physmimic/real2sim.py` 与 `scripts/g1_deploy_inference.py` 的具体实现。
