---
type: entity
project_id: flashmimic
arxiv: "2612.45543"
title: "FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL"
tags: [paper, humanoid, motion-tracking, whole-body-control, reinforcement-learning, off-policy, sim2real, unitree-g1, sjtu, shanghai-innovation-institute, tsinghua, berkeley, zju, buaa, tongji, fudan, motphys]
status: complete
updated: 2027-01-02
project: https://flashmimic.github.io/
code: https://github.com/caozx1110/FlashMimic
weights: https://huggingface.co/caozx1110/FlashMimic
summary: "FlashMimic 在刚体 MuJoCo Warp 中以离策略 FlashSAC、四通道 Vector-C51、双流 CUDA Graph 和 UVA 直接训练人形跟踪；单 H200 90 分钟清洗库 99.97% 无摔倒、95.12% 严格、8.34mm 局部误差，Real 另训后 G1 40/40 有系绳试验。"
original:
  - ../../sources/papers/flashmimic-arxiv-2612-45543.md
sources:
  - ../../sources/papers/flashmimic-arxiv-2612-45543.md
  - ../../sources/sites/flashmimic-project.md
  - ../../sources/repos/flashmimic.md
related:
  - ./paper-mimicnow.md
  - ./paper-supermimic.md
  - ./paper-flashsac.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/flashsac.md
---

# FlashMimic：无模型离策略强化学习的高速全身运动跟踪

## 一句话定义

不经学习型动力学模型反向传播，在真实刚体仿真器（非真实硬件）中直接积累并复用经验，训练一个低漂移、高精度的通用人形参考运动跟踪策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MFRL | Model-Free Reinforcement Learning | 不拟合用于策略迭代的动力学代理 |
| SAC | Soft Actor-Critic | 带熵目标的离策略 Actor-Critic |
| C51 | Categorical Distributional RL (51 original atoms) | 本文采用 201 atoms，预测价值分布 |
| PER | Prioritized Experience Replay | 按价值误差优先复用经验 |
| UVA | Unified Virtual Addressing | GPU 访问主机锁页动作库 |
| VFF | Velocity Feedforward | 参考速度前馈 |
| DR | Domain Randomization | 动力学及传感器扰动 |
| EMA | Exponential Moving Average | 策略或目标权重滑动平均 |

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Zhanxiang Cao、Simiao Wang、Mingrui Yu 等 20 人，Yue Gao 通讯 |
| 机构 | 上海交通大学、上海创智学院、清华大学 AIR、加州大学伯克利分校、浙江大学、北京航空航天大学、Northeastern University（原文未标城市）、同济大学、复旦大学、Lenovo Research、Motphys、清华大学 |
| 论文 | [arXiv:2612.45543v1](https://arxiv.org/abs/2612.45543v1)，2026-12-28，35 页含附录 A–H |
| 项目 | [FlashMimic](https://flashmimic.github.io/) · [Apache-2.0 代码](https://github.com/caozx1110/FlashMimic) · [仿真权重](https://huggingface.co/caozx1110/FlashMimic) |
| 本体 | G1 29DoF；T800 25DoF（独立从零训练，非共享权重） |

## 为什么重要

世界模型课程适于快速覆盖动作库，但模型误差、接触不连续与扰动会影响闭环精度。FlashMimic 以 off-policy 经验复用和 GPU 系统优化换取单卡效率，同时直接使用刚体物理进行 rollouts。评价应同时检查无摔倒、严格跟踪、根漂移、平滑性与训练预算；模型自由不意味着完全不用物理模型或没有误差。

## 核心机制与流程总览

1. 参考数据经过清洗、重定向、50Hz FK、可选 prototype core 与难尾起点采样； 按失败率回溯到失败前，优先覆盖空翻等稀少动作。训练中的难尾起点采样和 replay PER 是不同机制。
2. Zero-BN ResRMS actor（Welford 输入归一化冻结、UnitLinear）避免批统计受陈旧多技能轨迹影响。训练双 critic 使用特权状态、BN，以 4 个独立 C51 value 分布表示根轨迹、身体/末端、摆动足/净空、正则。
3. 根通道折扣 0.985、权重0.48；三个局部通道γ=0.96（步长20ms，有效尺度约0.5s），根尺度约1.33s；每通道 201 atoms、3-step，熵只进入身体通道，区分真正摔倒与片段超时的 bootstrap。宽/窄 Gaussian 核兼顾恢复与精跟踪，镜像和后期平滑改善覆盖。
4. 单进程双 CUDA stream：先产生 action snapshot，再让 physics graph 和 learner 更新重叠；按 sample event 和 learner 完成事件约束回放写入及 ring metadata 提交。UVA 让 GPU 读取主机锁页中的局部参考窗口，动作库 VRAM 42.49→0.082 GiB（不是整体显存）。

```mermaid
flowchart TD
  D["BONES-SEED 清洗与 50 Hz 参考 motion store"] --> S["原型难尾起点采样"]
  S --> O["历史本体观测及多尺度参考"]
  O --> A["Zero-BN ResRMS actor"]
  A --> C["29D 残差及参考前馈 PD 目标"]
  C --> P["200 Hz 刚体物理四子步"]
  P --> O
  P --> R["4 通道奖励和特权状态"]
  R --> B["GPU replay ring"]
  B --> Q["PER + 双 Vector-C51 critic"]
  Q --> U["离策略 actor 更新与 EMA"]
  U --> A
  U --> E["冻结 actor / ONNX 及 CPU Sim2Sim"]
```

## 输入输出与频率

默认 G1 actor 50Hz（20ms），仿真 200Hz（dt=5ms、decimation=4）。源码 `FlashMimicObsBuilder._assemble` 按特征组拼接十帧历史；下表为零基闭区间，按组内历史展平，不是逐帧 99D 交错的接口。

| 索引 | 维数 | 输入 |
|---|---:|---|
| 0–29 | 30 | IMU 骨盆角速度 |
| 30–319 | 290 | 相对默认姿态的关节位置（policy 顺序） |
| 320–609 | 290 | 关节速度 |
| 610–899 | 290 | 前一时刻解码后的物理 action，非原始 tanh 残差 |
| 900–929 | 30 | IMU 投影重力 |
| 930–989 | 60 | 当前姿态和航向对齐参考的相对 6D 旋转 |
| 990–1018 | 29 | 当前参考关节位置 |
| 1019–1748 | 730 | 10 个未来时刻 ×73D 参考特征 |

总计1749；未来 offsets 1,2,3,5,8,12,18,26,37,50（最长1s），每帧相对根位移3、旋转6、参考根线/角速度3+3、29+29关节参考位置和速度。并非测量全局根位置或本体线速度。训练 critic 额外294D=2043；Terrain 增加121D pelvis-yaw relative elevation scan，actor=1870。T800 actor=1545、输出25。

Actor ONNX 输出29D有界 dimensionless residual；下游解码叠加当前参考、下一步参考速度前馈、线性与立方残差，限幅并映射 policy/SDK joint order，形成位置目标。训练与实机的增益/限位配置必须区分。当前公开仿真 ONNX 不是 Real 权重。

## 源码运行时序图

按固定公开提交的 `src/flashmimic/cli/train.py`、`engine/runner.py`、`engine/algo.py` 及 `fast_learner.py`：不是世界模型推演。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as flashmimic-train
  participant R as TrainingRunner
  participant A as FlashSAC.advance
  participant G as env_graph
  participant L as Learner worker
  participant B as Replay ring
  CLI->>R: 校验 config 和 motion manifest
  R->>A: 初始化 learner 和预填充
  loop 每个收集迭代
    R->>A: 调度进度并 advance
    A->>A: FastExploreGraph.step
    par 物理 stream
      A->>G: replay 四物理子步
      G-->>A: obs / reward / done
    and 学习 stream
      A->>L: update
      L->>B: PER sample + event
      L->>L: critic 和 actor 更新
    end
    A->>B: 等 sample event 后写 transition
    A->>B: 等 learner 后 commit
    opt u 大于一
      A->>L: 主 stream 后续更新
    end
  end
  R-->>CLI: actor EMA / SWA 检查点
```

部署代码 `State_FlashMimic.cpp` 读取 motion pack 与 deploy.yaml，50Hz policy thread 依 IMU/编码器构建 observation，静态 ONNX 推理、解码到关节 target，写入 Unitree FSM 接口并记录遥测；有限状态回退独立处理故障。实机版需正确硬件契约与独立保护，不能直接使用公开仿真权重。

## 实验与评测：不要混用 Uni 和 Strict

Table 1 清洗库129,430（129,785 filtered raw 减5 jump、350 blacklist；不像 MimicNow 自家129,514）。Uni 根据每步 root 高度/倾斜阈值，不要求精确动作；Strict另有参考高度、姿态和双足误差阈值。L-MPJPE=14-body pelvis-frame 局部误差、根漂移=3D 全局误差，按有效前缀与片段平均，不把早摔之后未执行时间算为低误差证据。

| 方法（论文 Table 1） | 卡/纯训练 | n | Uni % | Strict % | L mm | Drift mm |
|---|---|---:|---:|---:|---:|---:|
| Same-MDP PPO | H200 90min | 1 | 95.78 | 35.11 | 33.32 | 343.6 |
| SuperMimic proprio | H200 90min | 2 | 99.92 | 88.12 | 23.54 | 102.3 |
| PartyMimic | H200 90min | 3 | 99.98 | 95.00 | 9.91 | 136.3 |
| FlashMimic 默认 | H200 90min | 3 | 99.97 | 95.12 | 8.34 | 56.0 |
| MimicNow clean | 5090 15min | 3 | 99.98 | 91.99 | 21.52 | 81.0 |
| FlashMimic 默认 | H200 15min | 2 | 99.88 | 91.99 | 10.13 | 85.6 |

58.9% 根漂移下降来自整套配方对比，不能简单因果归于无模型：根奖励、引擎、髋 pitch 139/88Nm 权限、GPU与预算均可能混杂。SuperMimic 官方行使用原生仿真器。Table 5 同引擎 n=2、30min同32平地片段测试57.8 vs 96.7mm drift，且学习器折扣、调参次数和物理环境步量不同；独立未见 terrain/floor split 与同片段拟合区分。

- 52未见演员12,878片段 Strict94.13%、8.66mm、61.5mm；LAFAN1-862 排除训练但用于调超参，Strict62.45%。MotionDecode-228 默认根漂移250.3mm，Uni macro81.4%，Ground60 33.9%（PartyMimic85.6%）；不是全面胜过 WM。
- 消融：无 prototype hard-tail 时空翻41/42→0/42，整体 Strict 却不必下降；说明尾部技能单独验收。无双尺度核局部误差8.34→10.70mm。6h 延长训练两个种子一个崩溃；3h非普适更好。
- 论文 Table 9 C6 定义为 20ms 单步 FIFO；官网/README 把对应成绩称60ms，不能混用；Table 5 另有20–60ms变量延迟。更强 DR C6 519/862，复合 C7 305.5/862，PartyMimic C7 Uni85.3%仍高于83.2%。
- Terrain 75/76 模拟场景（38×2，用于退火选择）；T800 独立模型99.68% Uni /91.38% Strict（早期语料）。未验证跨本体共享权重。
- 真机 Real 另在 H200 3h 训练并调整 deployment profile，10种动作40/40、24,500帧490s、零摔倒（单台G1平地松弛系绳）。双线程 ONNX CPU均值2.65ms、p99 3.29ms、max9.50ms；只算推理不等于通信闭环延迟。后空翻视频不计40次遥测；无外部定位、电流测量，名义PD需求不是实测扭矩。

## 与其他工作对比

- [MimicNow](./paper-mimicnow.md) 侧重世界模型课程筛查极端尾部与极快覆盖；这里的模型自由直接仿真路线在固定预算下精度好，但不保证更快达到完全无失败。
- [SuperMimic](./paper-supermimic.md) 通过学习型可微动力学短时 imagined rollout 和梯度优化；FlashMimic 依赖 replay sample reuse 与物理仿真吞吐。
- [FlashSAC](./paper-flashsac.md) 为底层离策略算法基础；增加四通道不同 γ、对称/尾部采样与硬件流水线以面向参考动作控制。
- 2026-12-31 时点官网及开源仓提供 **Fast 10–15min** opt-in 配方（compact replay、single-batch BN、paired_1x actor、新航空采样与预算），H200 15min n=3 99.95/94.22%、9.16mm/70.4mm，峰值124.6GiB；4090 10min n=2 99.77/88.50%、11.88mm/105.4mm，18.7GiB，均为厂方报告，非论文默认15min或真机。原始表与新配方分开保留。

## 2027-01-02 增量：45 分钟新配方与零训练 CPU 试玩

截至 2027-01-02，官方仓库 [固定提交 c63c3c1f](https://github.com/caozx1110/FlashMimic/tree/c63c3c1f2b254f60522e3f12a913d4db226c3cdb) 对 2026-12-31 已核查的 aa842c9a 新增 5 次提交；arXiv 仍是 v1，项目页的 data.js 仍按原论文指标展示，以下为代码仓库 2026-12-31/2027-01-01 的新增作者报告，不替换论文旧表。

| 最新 opt-in 配方（3 seeds EMA，单卡） | Uni / Strict | 局部 L / 漂移 mm | LAFAN1 Strict | 峰值 VRAM |
|---|---:|---:|---:|---:|
| H200 45 min | 99.98% / 95.36% | 8.29 / 56.0 | 65.24% | 133.4 GiB |
| H200 15 min | 99.95% / 94.45% | 9.03 / 65.7 | 62.10% | 133.4 GiB |
| H200 10 min | 99.94% / 93.79% | 9.40 / 71.0 | 60.09% | 132.5 GiB |
| RTX 4090 15 min | 99.90% / 91.42% | 10.53 / 83.7 | 50.93% | 19.5 GiB |
| RTX 4090 10 min | 99.82% / 89.53% | 11.47 / 97.0 | 45.51% | 19.3 GiB |

45 min 与两个 15 min 配方作者称均实现 3/3 种子 28/28 后空翻，所有五个配方 3/3 ONNX Gate 1、8/8 CPU Sim2Sim；28 个后空翻子集不是论文 42 个空翻口径。45 min 配方 24576 环境、8192 batch、512 ring、UTD=12、182250 调度步，actor paired_1x、critic 为全宽 dense（1024 hidden、expansion 2），actor-only Muon 学习率 0.011，critic time_left 使 2043D→2044D，actor ABI 仍 1749→29。短时配方使用 Z2 paired_1x critic 以降低 critic 计算；45 min 配方明确不用该 critic，短时优势不能泛化到长期。不同时间配方包含多项联合变更，不是单变量消融。README 的 45 min 是新实验的 wall-clock schedule，并非重新发布论文、低成本 8GB 训练或真机验证。

[固定版本训练文档](https://github.com/caozx1110/FlashMimic/tree/c63c3c1f2b254f60522e3f12a913d4db226c3cdb/docs/TRAINING_AND_EVAL.md) 与 [45min 配置](https://github.com/caozx1110/FlashMimic/tree/c63c3c1f2b254f60522e3f12a913d4db226c3cdb/configs/g1_h200_45m.yaml) 对齐。新 CPU 试玩入口 `flashmimic-prepare-data demo --output data/demo_g1` 构建三条 LAFAN1 G1 示例 50 Hz motion pack，配合 HF 默认仿真权重（仍为旧 revision，不是新 45 min 权重）及 `flashmimic-sim2sim` / Viser mesh-free 模式，不需下载完整 BONES-SEED。此处“一分钟”是作者的 quickstart 标签，未独立计时；真实准备、下载依网络和设备。新 C++17 适配器文档说明 pre-roll 后 frame-0 yaw 重新对齐且保留观测历史，ORT 环境与匹配配置 session 复用，改进同步阻尼与力矩估算；不把这些代码变更等同新增真机试验。详见[增量源码归档](../../sources/repos/flashmimic.md)。

## 结论

**核心判断：** 直接刚体仿真的离策略训练是世界模型路线的互补选择，尤其关心精度、漂移与接触变化时，但成本、摔倒/地面起身及真实硬件约束仍需分项验收。

1. 优先对齐训练/评价语料、严格成功阈值、重置策略和有效前缀。
2. 固定 PD 增益、力矩限制与动作尺度，再谈控制精度归因。
3. 训练耗时与包含预热/加载/评估的总墙钟分离，对不同 GPU 不只比分钟数。
4. 对控制接口验证观测维度、顺序、前馈、上次物理动作与频率，真实通信另测。
5. 区分 default 仿真权重与 Real 独立训练，不把 Sim2Sim 或数值 parity 当真机验收。

## 工程实践与局限

代码 Apache-2.0，官方固定 v0.2.0；训练、CPU Sim2Sim、ONNX、C++17部署适配器公开；HF 只有 seed42 default EMA 仿真用权重（129419/129430 Uni，123219/129430 Strict，非 n=3均值），其他 Real/Strong-DR/Terrain/T800 未确认发布。公开 YAML 的 torque guard 和 joint clamp 均为 false，明确禁止把该仿真包直接当硬件可部署的安全权重。官方16/24/32ms VFF实机 profiles及系绳试验仅是报告，不是通用硬件配置建议。

单RTX5090 32GB 3.06h wall/3h纯训练27.10GiB；4090 24GB 1.57h wall/1.5h纯训练19.24GiB；Consumer UVA host RAM≥64GiB。RTX3070 8GB 无官方完整训练复现配置，可在CPU检查已导出的仿真 ONNX；若训练先小库做资源与验证。BONES-SEED gated 与外部 mesh 需另备，数据许可单独审核。

本次验证：98 Python AST；官方 C++17 core/motion pack 检查 PASS（yaml-cpp adapter 跳过）；两 ONNX 与两 YAML SHA256=官方 manifest；8 个合成输入的 CPU raw/decoder ONNX 29D actions max diff 0，有限数，实际 YAML 校验返回 ok 同时报告禁用保护。3 项 config check 缺 torch 阻塞，未跑 GPU/完整仿真/实机或真实训练，不能宣称复现结果。

## 关联页面

- [MimicNow](./paper-mimicnow.md)
- [SuperMimic](./paper-supermimic.md)
- [FlashSAC](./paper-flashsac.md) · [FlashSAC 算法方法](../methods/flashsac.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [BFM 纵深](../../roadmap/depth-bfm.md)
- [RL 运控纵深](../../roadmap/depth-rl-locomotion.md)

## 参考来源

- [论文全文与附录核读](../../sources/papers/flashmimic-arxiv-2612-45543.md)
- [项目页及 HF 权重核对](../../sources/sites/flashmimic-project.md)
- [开源实现与本次离线验证](../../sources/repos/flashmimic.md)

## 推荐继续阅读

- [论文全文](https://arxiv.org/pdf/2612.45543v1)
- [官方代码](https://github.com/caozx1110/FlashMimic)
