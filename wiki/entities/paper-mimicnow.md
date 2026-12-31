---
type: entity
project_id: mimicnow
arxiv: "2612.39768"
title: "MimicNow: Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula"
tags: [paper, humanoid, motion-tracking, whole-body-control, world-model, reinforcement-learning, sim2real, unitree-g1, berkeley, uchicago]
status: complete
updated: 2026-12-31
project: https://mimicnow.github.io/
code: https://github.com/wangyenjen/MimicNow
weights: https://github.com/wangyenjen/MimicNow/tree/5b88138e0ceebb16f29b692da0d216090c216c86/checkpoints
summary: "MimicNow 用可微世界模型全库筛查、物理仿真 Thompson sampling、续接重置及几何可靠区软屏障，在单 RTX 5090 的 900 秒训练预算内清除 BONES-SEED 训练库 129,514 片段的仿真尾部失败；精确子集数字索引及10种子EMA权重现已公开；真机仅示范部分动作。"
related:
  - ./paper-flashmimic.md
  - ./paper-supermimic.md
  - ./bones-seed.md
  - ./blinkmimic.md
  - ./paper-xmimic-jax.md
  - ./paper-nablapo.md
  - ./paper-trust-what-repeats.md
  - ../concepts/bptt.md
  - ../concepts/whole-body-tracking-pipeline.md
  - ../methods/model-based-rl.md
  - ../methods/beyondmimic.md
sources:
  - ../../sources/papers/mimicnow-2026.md
  - ../../sources/sites/mimicnow-project.md
  - ../../sources/repos/mimicnow.md
original:
  - ../../sources/papers/mimicnow-2026.md
---

# MimicNow：世界模型课程驱动的分钟级全覆盖人形动作跟踪 / Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula

[论文 arXiv v1](https://arxiv.org/abs/2612.39768) · [项目主页](https://mimicnow.github.io/) · [代码](https://github.com/wangyenjen/MimicNow) · [10种子权重](https://github.com/wangyenjen/MimicNow/tree/5b88138e0ceebb16f29b692da0d216090c216c86/checkpoints) · [129,514 索引](https://github.com/wangyenjen/MimicNow/blob/5b88138e0ceebb16f29b692da0d216090c216c86/configs/bones_seed_paper_129514_indices.txt)

## 一句话定义

用同一可微世界模型同时做短时策略优化与全库失败筛查，再由真实物理仿真反馈筛选难片段、几何间隙约束阻止不可靠的接触梯度，目标不只是提高平均回报，而是清除整套训练动作库的少数失败。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WM | World Model | 学习仿真状态转移，供训练期短时想象及整库风险筛查 |
| BPTT | Backpropagation Through Time | 沿展开轨迹反传策略梯度；不要求物理仿真可微 |
| TS | Thompson Sampling | 根据失败/试验后验抽样挑选难片段 |
| EMA | Exponential Moving Average | 平滑 actor 参数，最终提交检查点 |
| MPJPE | Mean Per-Joint Position Error | 全局或局部对齐后的位置跟踪误差 |
| PD | Proportional-Derivative | 将 29 维策略输出转换为关节位置反馈控制目标 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Yen-Jen Wang、Shuying Deng、Haozhe Jiang、S. Shankar Sastry、Haozhi Qi、Pieter Abbeel |
| 机构 | 加州大学伯克利分校、芝加哥大学 |
| 原文 | [arXiv:2612.39768v1](https://arxiv.org/abs/2612.39768)，原19页作者PDF 2026-12-23；未核实会议录用 |
| 开放资料 | [项目](https://mimicnow.github.io/) · [浏览器演示](https://mimicnow.github.io/#demo) · [官方仓库](https://github.com/wangyenjen/MimicNow)（Apache-2.0，含10个种子EMA checkpoint） |
| 本体与训练预算 | Unitree G1 29-DoF；1×RTX 5090、900 s，MuJoCo Warp（Newton backend）；10 个训练种子 |
| 数据 | BONES-SEED 重定向训练库中含镜像的 129,514 条，项目页列约 263 小时；论文精确片段数字索引已公开（基于固定metadata中 sorted move_g1_path） |

## 为什么重要

在大规模动作库中，平均回报很高的 tracker 仍可能在某一个动作失败。在不同随机种子中，最后几个失败动作还可能毫无重叠，靠提前指定固定难片段的采样法难以清除全部长尾。其次，接触状态不连续，学到的模型虽然会预测状态，却可能允许腿部穿过另一条腿，因而提供不准确的策略梯度。

## 核心原理与流程总览

```mermaid
flowchart TD
  ref["重定向动作库与参考窗口"] --> sim["物理仿真采集：包含自碰撞"]
  actor["左右镜像等变 Actor"] --> sim
  sim --> replay["真实仿真转移与回放"]
  replay --> fit["8 步窗拟合动力学 WM"]
  replay --> imagination["32 步想象展开 BPTT"]
  fit --> imagination
  gap["离线 G1 间隙网络"] --> imagination
  imagination --> actor
  fit --> screening["冻结策略与 WM 并行全库风险筛查"]
  actor --> screening
  screening --> pool["风险候选及镜像池"]
  sim --> pool
  sim --> carry["每秒边界缓存状态与上一动作"]
  pool --> reset["Thompson sampling / 续接重置"]
  carry --> reset
  reset --> sim
  actor --> ema["EMA checkpoint"]
  ema --> eval["单独的物理仿真全库评价"]
```

1. **世界模型的两个角色：** 真实仿真采集转移，学习共享动力学；在 32 步预测上反传策略梯度。基础跟踪稳定后（约 8 分钟）用冻结 actor 与 WM 筛查全库，长动作分窗（500 帧，后续窗口提前 100 帧起跑），风险是峰值终止误差加身体位置误差项，超过 0.6 标记候选及镜像。无需在该筛查中调用物理仿真。风险筛查是召回工具，不是最终评价。
2. **Thompson sampling：** 最近三轮标记和近期物理仿真失败并入池；依据衰减失败与试验统计构造 Beta 后验，取每次采样中靠前的 1,024 个候选，然后复习。规则将 reset 约 60% 分给复习、20% 给逆序课程、20% 给基础参考簇；仿真已能通过的假阳性会降权。
3. **Carried-state reset：** 在完整或续接轮次每 1 s 边界缓存仿真状态和上一动作（2^17 个哈希槽）。片段内重置优先接续先前已积累的误差，使后段失败无需重复整段前缀；未命中从加入扰动的参考重置。并非把失败动作直接替换为新的真实动捕。
4. **镜像等变：** 用同一网络分别处理原输入和映射后的镜像输入，输出经反射还原后求均值；无须学习额外软对称损失就能严格满足左/右动作等变。模型里镜像索引和符号表遵循 G1 关节及姿态表示。
5. **可靠区屏障：** 离线利用机器人碰撞几何拟合两个间隙网络。假想 leg gap 小于 5 cm 时施加软 hinge 惩罚，其他 287 对目标间隙为 1 cm，按 10:1 权重、单项幅度裁剪；只修正 imagined actor objective（不改 critic 与评价回报）。Code 的 `LegClearance` 与 `Admissibility` 分别使用预拟合网络；后者有参考间隙 clamp，默认 floor=margin=1 cm。此机制不是显式安全约束，也非保证零自碰撞。
6. **初始可行姿态 P_init 与 EMA：** 对首帧腿间隙小于 1 cm 的片段进行 12 次 Gauss–Newton，朝 1.2 cm 目标修正腿关节， reference trajectory 不变。最终评估采用 EMA 策略而非实时训练权重。

## 输入输出与频率

| 模块 | 接口 |
|---|---|
| 参考帧 | 76-D：根位置 3、9 元旋转矩阵、世界系线/角速度 3+3、关节位置/速度各 29；从 120 Hz 数据变换到 50 Hz |
| Actor 观测每帧 99-D | 0–28 关节偏差；29–57 关节速度；58–60 骨盆系角速度；61–63 投影重力；64–92 上一动作；93–98 参考相对骨盆 6D 姿态。10 帧历史合计 990-D（重置时重复初始观测） |
| Actor 目标每帧 73-D | 0–2 当前参考航向坐标下根位移；3–8 6D 相对旋转；9–11 与 12–14 参考身体线/角速度；15–43 参考关节角；44–72 参考关节速度×0.1。未来 10 帧合计 730-D |
| Actor 运算 | 730→32-D 目标潜变量，拼 990-D 历史经 decoder 输出 29 关节归一化动作（包含参考 PD 先验与残差），映射为目标关节位置 |
| WM 与 critic | WM 133-D 输入（71 状态、29 动作、33 随机化参数），输出 70-D 状态增量；critic 914-D。二者用于训练，actor 运行时不需要继续拟合 WM |
| 频率 | 仿真控制周期 20 ms（50 Hz），4 个 5 ms 物理子步；32 步 imagined horizon 是 0.64 s 训练展开；真机展示策略 50 Hz，未给出低层电机 PD 频率 |
| 参数量 | Table VI：WM 8.823M、actor encoder 4.260M、decoder 4.857M、双 critic 0.535M，总计约 18.474M 可训练参数；另有 offline gap networks |

观测索引是单帧零基偏移，依源码 `mdp.py` / `symmetry.py`；关节排序取 `robot.G1_JOINT_NAMES`，与硬件总线 ID 不等价。此处不是语言指令到动作的 S1，也不是上层 loco-manipulation 任务规划器。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Tools as tools prepare scripts
  participant Entry as scripts/train.py
  participant Train as mimicnow/train.py
  participant Sim as Collector / TrackingSim
  participant WM as WorldModelLearner
  participant AC as ActorCriticLearner / ActorGraph
  participant Screen as screen_clips / FailureSegmentReset
  participant Eval as scripts/evaluate.py
  Tools->>Entry: states.npy + library.json + taxonomy
  Entry->>Train: YAML 参数、缓存与 900 s 时钟
  Train->>Sim: CompactMotionLib 与起始状态修正
  loop 训练
    Train->>Sim: collect / 物理 step、写 replay
    Sim-->>Screen: 真实失败与访问统计
    Train->>WM: 8 步 replay 窗，拟合 WM
    Train->>AC: 32 步解算，冻结 WM，扣除间隙代价
    AC-->>Train: 更新 actor、critic、EMA
    opt 周期风险筛查
      Train->>Screen: world_model_exam / live policy 与 WM
      Screen-->>Sim: flagged bins、Thompson sampling、续接状态
    end
  end
  Train-->>Entry: final.pt 与 timing.json
  Entry->>Eval: 若指定 evaluate，另起进程读取 final.pt
  Eval->>Sim: 确定性逐片段物理仿真
  Eval-->>Entry: 逐片段失败与误差 JSON
```

依据原固定提交 [07f72f3](https://github.com/wangyenjen/MimicNow/tree/07f72f375320cd3a3b7ab6db8d93742403cd8150)（复查最新 [5b88138](https://github.com/wangyenjen/MimicNow/tree/5b88138e0ceebb16f29b692da0d216090c216c86) 的5个后续commits仅增加索引、权重及README、数据准备实现，核心训练/评估入口未变） 的入口、`train.py`、`collector.py`、`world_learner.py`、`actor_graph.py`、`wm_screen.py`、`masked_reset.py` 和 `evaluate.py`。实际 CUDA 采集和学习流可重叠，图表示模块数据依赖而非 GPU 严格串行调度。

## 实验与评价口径及方法对比

**零失败定义**：在含自碰撞的固定物理评价条件下，从每条参考第一帧（按 P_init 处理）开始执行直至末尾或终止；骨盆高度绝对误差 > 0.25 m 或 R_zz 竖直分量差 > 0.8（不是 0.8 rad）为失败。无训练 episode 1000 步上限，评估每条一次，不加随机化、动作噪声或观测噪声，摩擦系数为 1。

| 方法（Table I） | GPU-hours | 零失败训练次数 | 平均失败片段数 | 归一化回报 |
|---|---:|---:|---:|---:|
| SuperMimic 原报告（双 H100，9.8 h） | 19.60 | 1/1 | 0 | 0.964 |
| SuperMimic（单 RTX 5090，15 min） | 0.25 | 0/5 | 495.8±86.2 | 0.896 |
| InstantTrack（同预算） | 0.25 | 0/5 | 196.6±47.9 | 0.921 |
| BlinkMimic（同预算） | 0.25 | 0/5 | 141.0±43.0 | 0.928 |
| XMimic（同预算） | 0.25 | 0/5 | 120.2±12.4 | 0.931 |
| NablaPO（同预算） | 0.25 | 0/5 | 27.8±3.6 | 0.952 |
| BlinkMimic 2（同预算） | 0.25 | 0/5 | 18.0±3.9 | 0.948 |
| MimicNow | 0.25 | 10/10 | 0 | 0.9535±0.0009 |

- 78.4× 是 19.6/0.25 的 GPU-hour 算术比；不同 GPU 与原生的评价/初始化协议并非完全对齐，不能说同机型普适提速 78.4×。15 min 基线按论文所述处理，NablaPO 为适应显存改了环境数等配置，其实际 846 s。
- 物理全库评估 314.5±4.8 s，而 WM 筛查 28.9 s；筛查首轮 12.6% 候选捕获 97% 的 332 真失败（五种子 live policy），不是预测精度 97%，候选精度约 0.4%。后轮召回随少量剩余失败波动。
- 去除筛查，迭代从 5,030 到 6,520 却增加 18.8 个失败/种子；去除屏障平均失败 17.2，整体回报反略高（0.956）。全库自接触步比 13.75%→0.24%，局部 MPJPE 19.4→21.4 mm，最差 0.01% 片段回报 0.347→0.633。
- 初始修正作用于 305/129,514 条（其中 231 条腿部网格重叠）。仅在评估关闭 P_init，10 个训练累计 11 个失败实例（4 条初始重叠动作），剩余 129,283 条仍每种子零失败。这个受控子集比只看最终全库覆盖更加透明。
- 真机 §V-D：同一 15 min 策略 zero-shot 部署于 50 Hz G1，Fig.1、8 展示起身、交叉步、倒退鸭步、舞蹈、挥拍、翻转落地及户外跑翻等选例。没有 129,514 条真机逐次完整评价，没有真机成功率分母；该结论仅为部署演示。

## 结论

**核心判断：** MimicNow 把分钟级动作跟踪从高平均回报推进到特定训练库的极端尾部覆盖，课程与几何先验需要与全库物理验证合看。

1. 复现报告必须把训练起止、缓存预热、一次性几何网络拟合及单独评估分别计时。
2. 对比同一套固定动作名单、终止条件、自碰撞设置与初始修正，并同时报告失败名、最差分位回报和 kinematic error，而不只看平均回报。
3. 筛查和物理评估不是相互替代：前者在训练内定位长尾并节约时间，后者提供真实模拟失败证据。
4. 真机部署需要另行确认实时 IO、安全和未见动作，不能用库内仿真覆盖替代独立泛化/硬件验收。

## 2026-12-30 源码更新复核

- 论文仍为 v1，原 §V-D 与 Fig.1/8 已报告部分动作的零样本真机演示，本次没有新增全库真机成绩。78.4× 为不同 GPU 的 GPU-hour 比；129,514 条零失败仍是训练库的物理仿真结果。
- 官方仓库更新至 [cca836c](https://github.com/wangyenjen/MimicNow/tree/cca836c588f8ece73d4598b877722aa4cc5e6968)。修复锁文件依赖安装、增加非 FP8 训练路径与 BF16/FP32 精度选项、Blackwell ptxas 编译问题，以及第三方许可证说明。RTX 3070 属于没有 FP8 Tensor Core 的机型，精度开关不保证 8 GB 可训练或在 15 分钟达全覆盖；仍需单独验证显存和耗时。
- README 新增社区本体及工具链接（含 mimic2real），是独立第三方工作，不能改写原论文真机验证或等同官方部署脚本。

## 工程实践与局限

- 开源训练/评估与权重入口见 [仓库归档](../../sources/repos/mimicnow.md)。要求 Python 3.12、CUDA 13、编译器和 Isaac Lab Newton，代码可辨识但本次仅语法、CLI 与 taxonomy 合成输入检查，未安装 GPU 全套依赖。
- 数据为门控 BONES-SEED，G1 压缩包约 23.5 GB；默认制备 142,220 条。12月24日更新发布 129,514 精确索引和 10 个 EMA checkpoint，实际逐行核验索引共129,514个互不重复、严格递增且范围0–142219，catalog hash header 为 a507daa44611020df8e4e6e13ffdf4c93ca6ee41ecc714a48d471cda450c4ef1。使用 `tools/prepare_bones_seed.py --workers 8 --clip-indices configs/bones_seed_paper_129514_indices.txt`，再执行 `tools/prepare_curricula.py`；摘要校验绑定metadata路径排序。由于门控数据并未下载，未独立重算真实metadata路径hash或运行全库，10个checkpoint由作者报告全0失败，平均0.9535±0.0009。
- README 说明 900 s 报告使用已热缓存；`warm_cache.py` 默认 420 s 丢弃式训练、一次约 8 min，之后的 900 s 仍包含该轮启动及编译；全库仿真评测约 5 分钟另跑；预拟合距离网络不计入。不要将 5090 速度直接外推至其他显卡。
- 自接触几何针对本体且软惩罚会轻微牺牲局部精度，特意要求身体互相接触、未知物体或非结构地形需重设计。没有证据保证新动作/地形/本体/接触的零失败，也未见独立 G1 真机部署脚本。
- [官方浏览器演示](https://mimicnow.github.io/#demo) 为 MuJoCo 互动，不能作为真机闭环验证，也非完整训练集评测。

## 关联页面

- [FlashMimic](./paper-flashmimic.md) — FlashMimic：无模型离策略、四通道价值与低漂移；不同库、GPU、Strict 阈值和真机协议分开。

- [SuperMimic](./paper-supermimic.md)：共享可微世界模型和长尾对照。
- [BONES-SEED](./bones-seed.md)：数据许可证与训练参考动作。
- [BlinkMimic](./blinkmimic.md)、[XMimic](./paper-xmimic-jax.md)、[NablaPO](./paper-nablapo.md)：分钟级跟踪的同预算比较。
- [Trust What Repeats](./paper-trust-what-repeats.md)：诊断想象梯度与尾部误差。
- [BPTT](../concepts/bptt.md)、[Model-Based RL](../methods/model-based-rl.md)、[BeyondMimic](../methods/beyondmimic.md)、[全身跟踪管线](../concepts/whole-body-tracking-pipeline.md)：算法与运动控制基础；BeyondMimic 提供身体跟踪奖励、锚定和参考动作跟踪背景。
- [行为基础模型纵深路线](../../roadmap/depth-bfm.md)、[RL Locomotion 纵深路线](../../roadmap/depth-rl-locomotion.md)：跟踪策略与仿真复现。

## 参考来源

- [原论文通读归档（全文、附录 A–F）](../../sources/papers/mimicnow-2026.md)
- [官方项目与演示核查](../../sources/sites/mimicnow-project.md)
- [官方仓库、源码与训练入口核查](../../sources/repos/mimicnow.md)

## 推荐继续阅读

- [MimicNow 论文](https://arxiv.org/abs/2612.39768)
- [SuperMimic 论文](https://arxiv.org/abs/2610.28480)
- [MimicNow 代码和可复现说明](https://github.com/wangyenjen/MimicNow/tree/5b88138e0ceebb16f29b692da0d216090c216c86)
