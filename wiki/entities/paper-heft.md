---
type: entity
tags:
  - paper
  - humanoid
  - teleoperation
  - whole-body
  - reinforcement-learning
  - motion-tracking
  - vr
  - payload
  - privileged-learning
  - unitree-g1
  - tsinghua
  - shanghai-pil
status: complete
updated: 2026-12-07
project_id: heft
arxiv: "2607.02332"
original: ../../sources/papers/heft_arxiv_2607_02332.md
venue: "arXiv"
project: https://heft.axell.top/
code: https://github.com/Axellwppr/motion_tracking
code_scope: "论文 arXiv:2607.02332 方法与实验对应全栈实现（main 训练管线与 sim2real 真机部署/checkpoint 分支）"
project_distinction: "HEFT 论文实体（arXiv:2607.02332，聚焦 PMG/WPC 算法、L7 24 kg 真机重载评测与基线对比）；仓库工程代码模块结构与脚本调用链见 axellwppr-motion-tracking。"
summary: "HEFT：PMG 从嘈杂 VR 跟踪人类意图 + WPC 窗化双手负载课程，在 G1 与全尺寸 L7（175 cm/65 kg）上实现 24 kg 级重载全身遥操作与高动态跟踪；训练/检查点开源。"
related:
  - ./egalahad-sim2real.md
  - ../tasks/teleoperation.md
  - ../tasks/loco-manipulation.md
  - ../concepts/whole-body-control.md
  - ../concepts/motion-retargeting.md
  - ./unitree-g1.md
  - ./paper-twist2.md
  - ./paper-twist.md
  - ./paper-telegate.md
  - ./paper-teleopit.md
  - ./nvidia-sonic.md
  - ./axellwppr-motion-tracking.md
sources:
  - ../../sources/sites/heft-project.md
  - ../../sources/papers/heft_arxiv_2607_02332.md
  - ../../sources/repos/axellwppr_motion_tracking.md
---

# HEFT

## 一句话定义

**HEFT**（*Heavy-Payload Full-size Humanoid Teleoperation with Privileged Motion Guidance and Windowed Payload Curriculum*，清华大学 / RobotEra / 上海期智研究院，arXiv:2607.02332）面向 **全尺寸人形重载全身遥操作**：从 **原始、嘈杂的 VR 参考流** 跟踪操作员意图，在 **Unitree G1** 与 **L7**（175 cm、65 kg 全尺寸人形）上用 **单一可部署策略** 同时覆盖 **高动态运动跟踪** 与 **双手总负载至 24 kg** 的搬运、深蹲、推物等任务。方法核心是 **PMG（Privileged Motion Guidance）**、**WPC（Windowed Payload Curriculum）** 与 **RMA 式师生适配器**；官方实现与检查点见 [Axellwppr/motion_tracking](https://github.com/Axellwppr/motion_tracking)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HEFT | HEavy-Payload Full-size humanoid Teleoperation | 重载全尺寸人形 VR 遥操作框架 |
| PMG | Privileged Motion Guidance | 部署吃 raw VR，训练用 offline clean 参考作奖励引导 |
| WPC | Windowed Payload Curriculum | 按 5 s 运动窗专家上界采样双手负载课程 |
| VR | Virtual Reality | 全身遥操作参考来源（含噪声与延迟） |
| WBT | Whole-Body Tracking | 全身参考运动跟踪低层接口 |
| RMA | Rapid Motor Adaptation | 师生潜变量对齐；部署仅保留 student + adapter |

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 清华大学（Tsinghua）、RobotEra、上海期智研究院（Shanghai PIL）；通讯 Jianyu Chen |
| 平台 | Unitree **G1**；全尺寸人形 **L7**（175 cm、65 kg） |
| 输入 | 本体感知 + 动作历史 + **原始 VR 参考流** $S_{\mathrm{raw},t}$ |
| 输出 | 关节位置命令 → **PD** 低层跟踪 |
| 仿真 | **mjlab** 1.3.0；三阶段 `train → adapt → finetune` |
| 真机负载 | 双手总负载 **至 24 kg**（不对称搬运、负重深蹲/行走、推物等） |
| 代码 | [motion_tracking](https://github.com/Axellwppr/motion_tracking)（`main` 训练；`sim2real` 部署与 checkpoint） |

## 为什么重要

- **重载与噪声 VR 同时成立：** 多数全身 tracking 假设 **干净重定向参考**；HEFT 明确在 **部署只吃 raw VR** 的前提下，用 **PMG** 把 offline 重建的 clean 运动仅留在训练期作监督，避免在线重建延迟。
- **负载课程按运动片段而非全局常数：** **WPC** 将轨迹切成 **5 s 窗口**，用 clean-reference **专家 rollout** 估计每窗可行负载上界，再随机采样双手腕施力——比单一全局负载日程更贴合支撑、转向、深蹲与摆臂等片段差异。
- **全尺寸真机验证：** 在 **L7** 上展示家务级遥操作、地面拾取、负重深蹲/行走与 **24 kg** 级双手搬运，填补社区在 **175 cm 级别人形** 重载 VR 遥操作上的公开案例空白。
- **与 TWIST2 / SONIC 正交对照：** 论文在 G1 上以 **SONIC、TWIST2 官方权重** 为跟踪基线，在 L7 上重训 TWIST2；HEFT 额外强调 **VR 噪声 + 双手负载** 联合鲁棒，而非仅追求无负载动态跟踪精度。

## 流程总览

```mermaid
flowchart TB
  subgraph offline [离线数据准备]
    vr["可部署 VR 轨迹录制"]
    recon["物理可行人体运动重建"]
    pair["raw / clean 重定向\n→ vr_paired"]
    vr --> recon --> pair
  end
  subgraph train [仿真训练（PMG + WPC）]
    raw_in["Student 观测\n本体 + 历史 + raw VR"]
    clean_tgt["Teacher / 奖励目标\nclean 参考 + 特权态"]
    wpc["WPC：5 s 窗\n双手腕负载采样"]
    adapt["Adapter 对齐\nteacher 潜变量 z"]
    policy["Student 策略 π"]
    pair --> raw_in
    pair --> clean_tgt
    clean_tgt --> wpc
    raw_in --> policy
    clean_tgt --> adapt
    policy --> adapt
  end
  subgraph deploy [真机部署]
    obs["本体 + raw VR"]
    student["Student π + Adapter"]
    pd["PD 关节跟踪"]
    g1["G1 / L7"]
    obs --> student --> pd --> g1
  end
  train --> deploy
```

## 核心机制（归纳）

### 1）Reference-conditioned payload teleoperation

- 部署观测 $o_t^{\mathrm{dep}}=(S_{\mathrm{prop},t},S_{\mathrm{raw},t})$，策略输出关节目标，由 **PD** 执行。
- 训练时每条轨迹采样 **窗口化负载日程**；奖励对 **对齐后的 clean target** 评估，而非对 raw 直接打分。
- 负载力施加于 **双手腕**；部署 **不观测负载状态**，鲁棒性来自仿真中的负载随机化。

### 2）Privileged Motion Guidance（PMG）

| 步骤 | 内容 |
|------|------|
| 1 | 录制 deployable VR，并 offline 重建物理可行人体运动 |
| 2 | raw / reconstructed 两路 **重定向** 为配对机器人参考 |
| 3 | Actor 输入 **raw**；reward / critic 对 **clean** 评估 |

典型 VR 噪声包括漂移、延迟、体坐标偏置与末端偏移；PMG 把「可部署输入」与「可评估目标」解耦。

### 3）Windowed Payload Curriculum（WPC）

- 按 **5 s** 划分运动窗；用 clean 专家 rollout 估计每窗负载上界 $\bar F_{i,k}$。
- 在 $[0,\bar F_{i,k}\,\mathrm{clip}(p/0.8,0,1)]$ 均匀采样；总负载在双手腕间随机分配，近重力方向施加并平滑。
- 对比 **TWIST2+FC**（FALCON 式力课程迁入 TWIST2）与 **w/o expert**（去掉专家窗上界）。

### 4）师生适配器（部署时可剥离 teacher）

- Teacher：$z_t=E_p(S_{\mathrm{clean},t},S_{\mathrm{priv},t})$。
- Adapter：$\hat z_t=E_a(S_{\mathrm{prop},t},S_{\mathrm{raw},t})$，最小化 $\|\hat z_t-z_t\|_2^2$。
- 部署仅保留 **student + adapter**；重建参考、窗上界、负载与仿真特权全部移除。

## 源码运行时序图

入口：训练三阶段串联 `bash train.sh`（内部以 `uv run torchrun` 调用 `scripts/train.py`），导出与评测 `uv run python scripts/eval.py --run_path <wandb_run> -p --export`；部署侧在 `sim2real` 分支依次启动 `uv run src/sim2sim.py --robot g1`（或 `l7` / `g1_sim2real` C++ bridge）、可选 `uv run python serve_xrobot_teleop.py --robot g1` 与 `uv run src/deploy.py --robot g1`。

```mermaid
sequenceDiagram
  autonumber
  participant SH as train.sh
  participant TR as scripts/train.py
  participant EV as SimpleEnv
  participant PO as PPOPolicy
  participant EX as eval.py 与 play.py
  participant VR as serve_xrobot_teleop.py
  participant DP as deploy.py Controller
  participant IO as sim2sim.py 与 g1_udp_bridge

  SH->>TR: torchrun 依次串联 +exp=train、+exp=adapt 与 +exp=finetune
  TR->>EV: make_env_policy 构建 SimpleEnv、MotionTrackingCommand 与 window_cap_hand_load
  EV->>EV: 加载 vr_paired clean/raw 切片并初始化 WindowLoadCapacityLookup
  loop 每个迭代采样 train_every 步后更新参数
    TR->>PO: get_rollout_policy 按阶段选择 encoder_priv+actor_teacher 或 adapt_module+actor_student
    TR->>EV: step_and_maybe_reset 步进 mjlab 仿真与 5 s 窗双手腕负载
    EV-->>TR: 返回 student raw 观测、teacher clean 目标及奖励
    TR->>PO: train_op 执行 _train_ppo 与 _train_estimator 对齐潜变量
  end
  EX->>PO: eval.py --export 载入检查点并用 ObsNorm.from_vecnorm 固化归一化
  EX-->>DP: export_onnx 导出 policy.onnx、policy.pt 与 policy.json
  opt sim2real 分支 VR 实时遥操作与低层 PD 控制
    IO-->>DP: UDPRobotHigh 回传关节状态 q/dq 与 IMU 姿态角速度
    VR->>DP: XRobotRetargetWorkerRuntime 经 ZMQ 向 TrackingPolicyRaw 发送重定向姿态
    DP->>IO: ONNXModule 推理动作并下发关节目标 q_des、kp、kd
  end
```

图依据：`Axellwppr/motion_tracking@731c3c4`（`main` 分支）与 `Axellwppr/motion_tracking@0d5ba31`（`sim2real` 分支，2026-12-07 核对），通读两分支 `README.md`、`train.sh`、`scripts/train.py`、`scripts/eval.py`、`scripts/utils/helpers.py`、`scripts/utils/play.py`、`active_adaptation/envs/base.py`、`active_adaptation/envs/locomotion.py`、`active_adaptation/envs/mdp/commands/motion_tracking/core.py`、`active_adaptation/envs/mdp/randomizations/core.py`、`active_adaptation/utils/window_load_capacity.py`、`active_adaptation/learning/ppo/ppo.py`、`active_adaptation/utils/export.py`、`sim2real/src/deploy.py`、`sim2real/src/sim2sim.py`、`sim2real/src/runtime/policy.py` 与 `sim2real/teleop/serve_xrobot_teleop.py`；未下载外部数据集或运行训练与真机部署。

## 真机演示（项目页公开）

| 类别 | 示例 |
|------|------|
| 家务遥操作 | 整理、备餐、冰箱装载、搬水壶、书架/显示器摆放、铺床、清洁、蒸汽熨烫等 |
| 基础全身 | locomotion、2 kg 拾放、3 kg 搬运、地面拾取、深蹲、跪姿 |
| 重载 | 10 kg 不对称搬运、2×12 kg 负重深蹲/行走、5 kg 搬运、推物；**总负载至 24 kg** |
| 高动态跟踪 | G1（训练含 5% OmniXtreme）与 L7（SEED 高动态子集）分别评测 |

## 对比

| 对照路线 | 训练或部署方式 | HEFT 的改动 |
|---|---|---|
| TWIST2 风格参考跟踪 | 直接跟踪输入参考 | HEFT 在训练期引入 Privileged Motion Guidance（PMG），以重建的干净运动指导对嘈杂原始 VR 参考的跟踪 |
| 全局负载课程 | 各运动片段共享负载训练日程 | Windowed Payload Curriculum（WPC）按短时间窗的运动难度与负载调整训练分布 |
| HEFT | PMG + WPC 联合用于重载遥操作 | 在 G1/L7 上演示高负载动态动作；不意味着其他本体无需重新训练 |

两项机制应分别对照论文消融，不将 24 kg 演示误写为所有任务的统一安全负载；见 [论文](https://arxiv.org/abs/2607.02332) 与 [全文核对归档](../../sources/papers/heft_arxiv_2607_02332.md)。


## 结论

**HEFT 的真正命题是「部署端只吃 raw VR」：把干净参考、专家窗上界与仿真特权全部关在训练期，换来单一可部署策略同时扛住 VR 噪声与双手 24 kg 负载。**

- PMG 的关键是把 **可部署输入** 与 **可评估目标** 解耦：actor 吃 raw VR，reward / critic 对齐后的 clean 参考评估——它不是在线运动重建，部署时 teacher、重建参考与特权态全部剥离，只留 student + adapter。
- WPC 的关键是负载课程按 **5 s 运动窗** 而非全局常数：用 clean 专家 rollout 估每窗上界再采样、在双手腕间随机分配，因为支撑、转向、深蹲、摆臂各段的可行负载本就不同（对照 TWIST2+FC 与 w/o expert 消融）。
- 适用边界：策略 **不观测负载状态**，鲁棒性完全来自仿真随机化；极端未见负载分布或非双手腕施力场景可能失效，这与力传感闭环是两条路。
- 工程门槛在数据而非代码：训练与 `sim2real` checkpoint 已开源，但完整 VR→重建→配对工作流、训练集与 WPC 窗标签仍待发布，当前仅有 G1 烟测 memdataset。
- 路线对照：[TeleGate](./paper-telegate.md) 用门控冻结专家覆盖多动态类，HEFT 坚持 **单策略** 同时吃重载 + 高动态 + 噪声 VR，更贴近「一条 LLC 直接跟 VR」的部署形态；G1 上以 SONIC / TWIST2 官方权重为基线，而全尺寸 L7（175 cm / 65 kg）的重载验证是本文独有的公开案例。

## 常见误区或局限

- **不是在线运动重建：** PMG 的 clean 参考仅用于 **训练期** reward / teacher；部署仍依赖 **raw VR**，需提前录制并 offline 配对数据，完整 VR→重建→配对 **公开工作流尚未发布**。
- **负载不可直接观测：** 与力传感闭环不同，策略靠仿真随机化学鲁棒；极端未见负载分布或非双手腕施力场景可能失效。
- **数据与标签仍部分闭源：** 完整训练集、WPC 窗标签与 PMG 配对大数据 **计划后续发布**；当前仅有 G1 烟测 memdataset 与 `sim2real` checkpoint。
- **与 TeleGate 路线不同：** [TeleGate](./paper-telegate.md) 用 **门控冻结专家** 解决多动态类跟踪；HEFT 坚持 **单策略** 覆盖重载 + 高动态 + 噪声 VR，工程上更贴近「一条 LLC 跟 VR」部署。

## 关联页面

- VR 便携采集对照：[paper-twist2.md](./paper-twist2.md)、[paper-twist.md](./paper-twist.md)
- 全身体+连续灵巧手对照：[paper-teleopit.md](./paper-teleopit.md)
- 规模化无负载跟踪：[sonic-motion-tracking.md](./nvidia-sonic.md)
- 惯性动捕门控专家遥操作：[paper-telegate.md](./paper-telegate.md)
- 任务语境：[teleoperation.md](../tasks/teleoperation.md)、[loco-manipulation.md](../tasks/loco-manipulation.md)
- 代码栈：[axellwppr-motion-tracking.md](./axellwppr-motion-tracking.md)

## 实验与评测（项目页）

| 持出集 | 指标 / 用途 |
|--------|-------------|
| 8 条噪声 VR（DVR） | PMG：无负载跟踪；水平根误差等 |
| 100 高动态 SEED | 高动态成功率、MPJPE、体坐标速度/角速度误差 |
| 100 随机 SEED | 一般跟踪 + **0–30 kg** 双手负载扫描（WPC） |

G1 对比 **SONIC**、**TWIST2** 官方 checkpoint；L7 对比重训 **TWIST2**。PMG 消融含 w/o noise、w/ noise；WPC 消融含 w/o expert、TWIST2+FC。

## 工程实践

以下均来自论文全文（arXiv v1）附录与实验节；本页未独立复现。

**数据规模（附录 A）**

| 集合 | 片段数 | 时长 |
|------|--------|------|
| SEED 训练库 | 61,612 | 134.35 h |
| 100STYLE | 810 | 18.78 h |
| LaFAN1 | 40 | 2.19 h |
| 配对 VR 训练集 | 643 | 6.08 h |
| 评测：DVR / Drandom / Ddynamic | 8 / 100 / 100 | 52.26 s / 21.62 min / 8.23 min |

- Ddynamic 由 SEED 参考统计（根速度/加速度、高度变化、偏航、关节速度/加速度，50 Hz，百分位归一化加权）取 top-100，不依赖策略 rollout。
- 配对 VR 片段用 RoHM（扩散式离线重建，基于 SMPL-X 输出）清洗；mocap 片段 raw = clean。另训一个 clean 参考专家，既过滤动力学不一致的 mocap 片段，也给 WPC 打标签。

**训练设置（附录 D）**

- 网络：teacher/student actor 均为 MLP [1024,1024,512]；critic [1024,512,512]；特权编码器 [512]→256 维 z；adapter [1024,512]→256 维。
- PPO：8×8192 并行环境，物理步长 0.005 s / 控制 0.02 s（50 Hz），rollout 32 步，3 epoch / 8 minibatch，γ=0.99、GAE 0.95、clip 0.2、adapter loss 权重 0.2，预算 5×10^9 帧；流程为 teacher（PPO）→ adapter 蒸馏 → student 微调。
- 奖励：形如 w·exp(−e/σ)，对 13 个关键刚体；含根位姿/速度、关键点位置/旋转/速度、关节项、存活（3.0）、参考足端滞空（5.0）及关节速度/动作变化/限位/力矩限位正则；跟踪目标用 S_clean。
- 观测：student 用较短参考窗（含未来与历史），因未来目标需缓冲在线 VR 流、会直接增加遥操作延迟；teacher 可用更长前瞻；另有本体历史与 8 步历史动作。nq=29（G1、L7 相同）。
- WPC 细节：5 s 无重叠窗；从 30 kg 起以 5 kg 递减 rollout，最大不终止的负载为上界（标注时关闭观测噪声与域随机化）；训练时 U(0, 上界·clip(p/0.8,0,1))，加力于左右腕滚转连杆、随机分配、方向在 12° 锥内。

**硬件与部署**

- L7：175 cm、65 kg、29 个驱动关节；仅部署 student + adapter，只用可部署观测，全程同一策略、不切换任务控制器。真机任务（附录 E.1）：5 kg 背包、8 kg 小桌、5 kg 篮子、10 kg 水瓶不对称搬运、2×12 kg 壶铃行走/深蹲、推轮式架（质量未测）。
- 论文未给出 VR 设备型号、机载算力、推理频率或端到端延迟数值（未披露）。

**结果参照与坑**

- 仿真无负载：PMG 在 DVR 上最终水平根误差 G1 0.544 m、L7 0.560 m；Drandom MPJPE 0.021 m（SONIC 0.043、TWIST2 0.061，G1）、0.036 m（TWIST2 0.099，L7）。SONIC 因算力未迁移到 L7。
- 负载扫描：WPC 20 kg 内成功率高，25 kg 90%、30 kg 75%；w/o expert 80%/62%；TWIST2+FC 35%/29%。Ddynamic 无负载成功率 0.73 vs w/o expert 0.64 vs TWIST2+FC 0.10。
- 局限（论文第 6 节）：换机器人/追踪器/动作库需重跑数据准备与 WPC 标注；负载仅建模为腕部外力，不含抓取质量、物体几何、滑动、依靠等环境支撑接触；真机仅验证一个平台。VR 噪声不是独立高斯噪声，单靠重定向或通用噪声增广无法消除，需配对数据。

## 参考来源

- [heft-project.md](../../sources/sites/heft-project.md) — 官方项目页一手摘录
- [heft_arxiv_2607_02332.md](../../sources/papers/heft_arxiv_2607_02332.md) — 论文与仓库策展归档
- [axellwppr_motion_tracking.md](../../sources/repos/axellwppr_motion_tracking.md) — 训练/导出/部署管线
- 论文：<https://arxiv.org/abs/2607.02332>

## 推荐继续阅读

- [HEFT 项目页](https://heft.axell.top/)
- [motion_tracking GitHub](https://github.com/Axellwppr/motion_tracking)（`sim2real` 分支检查点）
- [TWIST2（便携 VR 采集对照）](./paper-twist2.md)
- [SONIC（规模化 tracking 对照）](./nvidia-sonic.md)
- [TeleGate（门控专家遥操作对照）](./paper-telegate.md)
- [Teleopit（全身体+连续灵巧手对照）](./paper-teleopit.md)
