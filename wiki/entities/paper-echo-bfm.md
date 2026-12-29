---
type: entity
tags: [paper, humanoid, bfm, behavior-foundation-model, in-context-learning, whole-body, motion-tracking, reinforcement-learning, sim2real, unitree-g1]
status: complete
updated: 2026-12-29
project_id: echo-bfm
arxiv: "2611.25778"
venue: "arXiv v2 (2026-12-13)"
repo: https://github.com/Gamma-Robot/ECHO
project: https://mwondering.github.io/echo-bfm/
original: ../../sources/papers/echo_bfm_arxiv_2611_25778.md
summary: "ECHO：MIAS 训练广覆盖人形行为先验；CRA 从交互历史识别动力学上下文并修正冻结先验，在 G1 上演示全身遥操作与负载适应；训练与 G1 部署源码、两个 ONNX 权重已发布。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../concepts/whole-body-control.md
  - ../tasks/teleoperation.md
  - ../tasks/locomotion.md
  - ../methods/reinforcement-learning.md
  - ./unitree-g1.md
  - ./paper-heft.md
  - ./nvidia-sonic.md
  - ./paper-bfm-zero.md
sources:
  - ../../sources/papers/echo_bfm_arxiv_2611_25778.md
  - ../../sources/sites/echo-bfm-project.md
  - ../../sources/repos/echo-bfm-website.md
  - ../../sources/repos/echo-training.md
  - ../../sources/repos/echo-deploy.md
---

# ECHO：用于人形全身控制的上下文行为基础模型 / In-Context Behavior Foundation Model for Humanoid Whole-Body Control

> 一手入口：[论文 v2](https://arxiv.org/abs/2611.25778v2) · [项目与交互 Demo](https://mwondering.github.io/echo-bfm/) · [训练源码](https://github.com/Gamma-Robot/ECHO) · [G1 部署及 ONNX](https://github.com/Gamma-Robot/ECHO_deploy)

## 一句话定义

**ECHO**（arXiv:2611.25778v2，2026-12-13）先用 **MIAS** 训练广覆盖的人形全身动作跟踪先验 **ECHO-PRE**，再以 **CRA** 从本体状态—动作历史学习动力学上下文，对冻结先验的动作施加残差修正，**部署不需在线梯度更新**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ECHO | In-Context Behavior Foundation Model for Humanoid Whole-Body Control | 人形全身控制的上下文行为基础模型 |
| BFM | Behavior Foundation Model | 通用动作/技能先验 |
| MIAS | Mixed and Annealed Sampling | 失败回退、均匀/难例抽样并退火 |
| CRA | Context Representation and Residual Adaptation | 动力学上下文表征与动作残差适配 |
| NDR / HDR | Necessary / Heavy Domain Randomization | 基础与强域随机化设置 |
| PPO | Proximal Policy Optimization | 训练跟踪先验与残差策略的强化学习优化器 |
| MPJPE | Mean Per Joint Position Error | 全身轨迹跟踪误差 |

## 核心信息

| 字段 | 内容 |
|------|------|
| 论文 | [γ-BFM / ECHO（arXiv:2611.25778v2）](https://arxiv.org/abs/2611.25778) |
| 机构 | 浙江大学、中国电信人工智能研究院（TeleAI）、上海科技大学、上海交通大学、Gamma Robotics |
| 作者 | Xingyi Wang、Bin Li、Jiyuan Shi、Chenyun Zhang、Weiji Xie、Xiangyu Miao、Junsong Wu、Wei Song、Shiqiang Zhu、Chenjia Bai、Xuelong Li（v2 新增） |
| 平台 | Unitree G1，mjlab / PPO 训练，MuJoCo CPU 仿真评测 |
| 动作数据 | 220,560 序列 / 222.46M 帧 / 1,235.88 h（50 Hz，过滤后） |
| 项目主页 | [ECHO 官方页](https://mwondering.github.io/echo-bfm/) |
| 公开状态 | 2026-12-29 核查：[训练仓 Apache-2.0（CRA MIT）](https://github.com/Gamma-Robot/ECHO)、[部署仓 MIT](https://github.com/Gamma-Robot/ECHO_deploy)，提供 ECHO-PRE 与 CRA-NDR 的 ONNX LFS 指针；未确认 HDR / ECHO-H 权重及完整训练数据公开 |

## 为什么重要

大规模行为基础模型可以「会很多动作」，但在不同负载、摩擦、质量分布与执行器参数下，准确执行同一动作的控制响应不同。ECHO 将「能力覆盖」与「物性适配」分开：**行为先验负责做什么，历史编码与残差负责当前动力学下怎么做**。它属于 [BFM](../concepts/behavior-foundation-model.md) 与 [Whole-Body Control](../concepts/whole-body-control.md) 的交叉，也将动力学交互历史作为 [ICL](../../roadmap/depth-icl.md) 的一种上下文，而不是语言提示或人类示范的 in-context 任务学习。

## 流程总览

下图依据论文 Fig. 2、§3 绘制，是**论文方法数据流**，非官方代码调用时序。

```mermaid
flowchart TB
  motions["多类全身参考动作数据"] --> mias["MIAS：失败回退 + 均匀 + 自适应采样并退火"]
  mias --> prior["PPO 训练 ECHO-PRE 行为先验"]
  prior --> frozen["冻结先验，收集状态-动作 rollout"]
  frozen --> hist["短期历史 + 同 session 长期记忆"]
  hist --> encoder["上下文编码器 Eφ"]
  encoder --> latent["动力学潜变量 z"]
  latent --> pred["多步动力学预测损失"]
  latent --> align["跨运动物理邻域 soft alignment"]
  physics["训练期物理参数与特权状态"] --> pred
  physics --> align
  prior --> act0["先验动作 aθ"]
  latent --> adapt["残差策略 πΔ"]
  act0 --> adapt
  adapt --> action["最终动作 aθ + aΔ"]
  action --> robot["仿真 / G1 状态转移"]
  robot --> hist
```

## 核心机制（论文 §3 与附录 A）

### MIAS：单阶段学高动态与日常动作

把每条参考运动分成时间 bin，失败率作为难度。失败后将 rewind、uniform、adaptive 三路各赋 1/3；正常结束后 uniform / adaptive 各 1/2。自适应采样提高失败片段被练习的概率，同时通过温度增长、采样概率上限逐步收紧保持动作覆盖率。原文用于单一 ECHO-PRE，覆盖日常运动、极限特技、地面接触与地形动作。

### CRA：从交互历史中读取物理环境

- 历史 `H_t` 由已执行的本体状态与动作构成；短期历史含最近响应，长期记忆保存同物理 session 下的较早片段；换动作/episode 清短期，换物理 session 清全部。
- 上下文编码 `z_t = Eφ(H_t)`。使用**多步未来状态、接触与力预测**的 `L_pred` 加上**跨动作物理邻域 soft alignment** 的 `L_soft` 训练编码器。对齐依据训练期的物理配置真值；部署时不会直接读取隐藏的摩擦或负载。
- 预测器只在编码器训练阶段使用，不是部署时显式的世界模型。

### 残差执行：冻结行为能力

冻结先验与上下文编码器，训练残差 actor。论文 Eq. (13)：

```text
a_prior = πθ(本体与参考运动输入)
z       = Eφ(有效状态-动作历史)
a_final = a_prior + πΔ(本体, 参考运动, z, a_prior)
```

上述为原文接口意译，**非官方源码 API**。ECHO-PRE 仅在 NDR 预训练；CRA 可用 NDR 得到 ECHO-N，或用额外四肢负载的 HDR 得到 ECHO-H。HDR 负载每只手 0–2.5 kg、每小腿 0–4 kg，理论上界合计 13 kg。

## 实验与评测

以下数据来自论文表 2、3、4、8、9，未做独立复现。

| 场景 | 结果 | 边界 |
|------|------|------|
| AMASS-2000-Random（训练未见） | ECHO-PRE SR 0.9832；ECHO-N 0.9827 | CRA 改善跟踪误差，但非所有 SR 都提升 |
| BONES-SEED-100-HighDynamic（训练分布内） | 去 MIAS 0.4500 → ECHO-PRE 0.7200 → ECHO-N 0.7633（SR） | 验证采样配方对困难动作的影响，不是 OOD 测试 |
| HDR 随机物性 | ECHO-H SR 0.8922；RMA-Teacher 0.8827；RMA-Student 0.8700 | ECHO-H 领先 5 项指标中的 4 项 |
| LAFAN-40 物性表征 | 环境分类 97.478%、跨动作检索 mAP 93.872% | 表征能跨运动组织物性信息 |
| 50→450 步上下文 | 分类准确率 91.967%→98.403%，mAP 75.778%→96.165% | 更长历史提升环境可辨识度 |
| Unitree G1 真机 | 四种参考动作，每 checkpoint 每动作 10 次；负载组 ECHO-H 四项 MPJPE-L 均优于 Vanilla/RMA-Student | 负载组是每小腿 2 kg，不等于其他演示配置 |

官方还展示 G1 的后空翻、贴地动作、楼梯与坡道遥操作、四肢合计 10 kg 负载动作；**演示能力不能直接替代开放场景定量成功率**。

## 与其他工作对比

| 路线 | 重点 | 与 ECHO 的区别 |
|------|------|----------------|
| [SONIC](./nvidia-sonic.md) | 大规模多动作跟踪与 scaling | ECHO 进一步显式学交互物性上下文并做动作残差修正 |
| [HEFT](./paper-heft.md) | 噪声 VR + 窗化负载课程 | ECHO 更聚焦跨环境物性适配，而非窗口化负载数据监督 |
| [BFM-Zero](./paper-bfm-zero.md) | FB 表征与多任务 latent prompt | 「目标条件行为」不同于「环境动力学条件动作修正」 |
| RMA / Any2Track（作者实验基线） | 历史编码或特权参数适配 | ECHO 以预测损失 + 物理邻域对齐训练更可用的物理潜空间 |

## 结论

**核心不是只扩大动作库，而是以冻结通用行为先验 + 动力学上下文残差，让同一参考动作适应不同环境。**

1. **MIAS 的价值可通过难例消融直接观察**：高动态 SR 从去 MIAS 0.4500 提升至 ECHO-PRE 0.7200。
2. **物理潜变量不等于任意历史编码**：多步预测让质量、摩擦可读；跨动作 soft alignment 让环境表示一致。
3. **无测试时更新不等于没有记忆维护**：session 内长期历史、物理参数突变与缓存失效是实机设计边界。
4. **分开看泛化维度**：AMASS OOD 运动、BONES-SEED 训练分布内技能、HDR 物性变化与真机四动作是不同协议。
5. **当前复现边界**：训练与部署仓已公开，ONNX 仅见 PRE / CRA-NDR；原始训练数据和 HDR 权重仍需核实，不能将作者真机结果视为已独立复现。

## 工程实践

| 项目 | 复现与部署检查 |
|------|----------------|
| 数据/仿真 | 作者使用 1,235.88 h 过滤后 MotionDecode/BONES-SEED/100STYLE/LAFAN1；PPO + mjlab |
| 观测 | actor 用本体历史、关键刚体、参考状态/误差；critic 可见训练特权；详见表 6 |
| 控制 | 论文奖励步长 `Δt=0.02 s`（50 Hz 控制）；比较 SR、global/root-relative MPJPE 和接触相关误差 |
| 域随机化 | 区分 NDR 和 HDR；记录四肢负载、CoM 与惯量变化 |
| 开放程度 | 训练仓含 MIAS、CRA 编码器/残差 PPO，部署仓含 CPU ONNX、C++ DDS 桥、MuJoCo 与 Pico/Xsens/录制回放入口 |
| 工程定位 | `mwondering/echo-bfm` 为项目主页静态库 |

### 2026-12-29 发布代码：G1 部署接口

固定部署提交 [0e64c01](https://github.com/Gamma-Robot/ECHO_deploy/tree/0e64c01cd11daac1a3295f216bb62e2a1aa95bf1) 的 `policy.json`、`src/runtime/policy.py`、`spv5_observation.py` 与 `cra_observation.py`：

| 输入 / 输出 | ECHO-PRE | CRA-NDR |
|---|---|---|
| 本体与参考 | 8199 = 根四元数 4 + 50×122 本体历史 + 50×38 参考（-42 至 +7 步）+ 13×15 关键刚体 | 同一 8199 |
| 交互历史 | 无额外输入 | short_history 50×273；short_valid 50；memory_chunks 30×10×273；memory_valid 30；latent_history 4×64 |
| 原始浮点元素总数（batch=1） | 8199 | 104085（六个独立张量，非单一 Actor MLP 的输入宽度） |
| 输出 | action 29 | action 29、latent 64、prior_action 29 |

122 维最新本体帧依次为关节位置 29、速度 29、投影重力 3、机体角速度 3、上次动作 29、关节力矩 29；完整交互由前状态 122 + 动作 29 + 后状态 122 构成。短期 50 步（1 s），长期 30 个 10 步块（6 s），有效掩码避免无效历史，换动作保留完整长期块、物理 session 重置则清空。策略 CPU ONNX Runtime 输出经缩放和关节顺序映射，再加默认位置；不是直接输出电机力矩。

- 论文训练 50 Hz、四物理子步（200 Hz）；当前部署 MuJoCo 配置 500 Hz / state_decimation 10，DDS 桥配置 1000 Hz / state_decimation 20、默认 timer 推送状态 50 Hz。Python 控制器等下一份状态后发动作；C++ `on_udp_command` 收到新指令才发布 DDS LowCmd，并非按 1 kHz 重发策略目标。频率配置不等于实测硬件时延或电机内环带宽。`process_state` 对跳号报警但仍接受较新的状态，历史 mask 表示已填充交互而非连续源时钟；7 s 是连续 50 Hz 的名义历史容量，不是测得的载荷适应时延。控制工作耗时统计不含等待状态。
- ECHO-PRE LFS 99,846,300 B（103500 迭代导出）；CRA-NDR LFS 113,237,552 B（6000 迭代 checkpoint）。当前发布仅确认 LFS 指针、元数据与接口，未下载并运行二进制权重。
- 训练 README 默认每 worker 15,360 flat + 每地形 256，最多四 GPU，输入外部动作库及排除列表；CRA 训练需要 prior .pt 与 context .pt，发布 ONNX 不等于可恢复训练。源码 NDR 配置允许每手 0–1.5 kg，论文表 7 NDR 为 0；不要混用。ECHO-H 论文 HDR 结果不代表公开 CRA-NDR 权重的实测性能。
- 本地对固定源码 161 个 Python 文件 AST 解析通过；原仓库 CRA memory 五项 NumPy 单元测试在仅替代未安装的 MuJoCo import 后通过（无仿真调用）。未执行 GPU 训练、ONNX 推理、DDS 真机或交互 Demo。

## 源码运行时序图

训练入口对齐 [ECHO 固定提交](https://github.com/Gamma-Robot/ECHO/tree/49f0fe1c45a16a188e54e0e1ea70c6732146d2c6)：

```mermaid
sequenceDiagram
    participant S as scripts/train.sh
    participant T as scripts/train.py
    participant P as TrackingRunner
    participant C as cra/online/train.py
    participant R as CraRunner
    S->>T: Hydra config echo_pre
    T->>P: 构建环境并 learn
    P-->>C: ECHO-PRE checkpoint
    C->>C: 冻结 prior rollout 与 context/predictor 优化
    C-->>R: context checkpoint
    T->>R: cra_terrain 或 cra_ndr
    R->>R: ContextVecEnv 冻结 prior 与 encoder，训练残差 PPO
```

部署入口：

```mermaid
sequenceDiagram
    participant M as Pico / Xsens / replay
    participant B as sim2sim.py 或 G1 DDS bridge
    participant D as deploy.py Controller
    participant O as SPV52 / CraObservation
    participant P as ONNXModule
    M-->>D: 参考运动
    loop 新状态约 50 Hz
      B->>D: UDP 本体状态
      D->>O: update_obs
      O->>P: 本体与参考，CRA 有效历史
      P-->>D: 29 维动作，CRA latent
      D->>B: 缩放和默认位置，UDP 关节目标
      B->>B: MuJoCo PD 或 DDS LowCmd
    end
```

## 局限与风险

- 物理上下文训练依赖仿真 rollout 与特权参数，随机化范围以外物性尚需更多实测。
- 长期记忆假设 session 内物理参数不变；中途突变会让已有上下文过时。
- 真机仅 Unitree G1 参考条件控制，跨机体与自主任务规划未验证。
- 展示站只用于网页构建；独立训练/部署仓已开放。权重运行、真机安全及更广泛扰动的效果未独立验证。

## 关联页面

- [BFM 概念](../concepts/behavior-foundation-model.md)
- [Whole-Body Control](../concepts/whole-body-control.md)
- [Unitree G1](./unitree-g1.md)
- [SONIC](./nvidia-sonic.md)、[HEFT](./paper-heft.md)
- [BFM 纵深](../../roadmap/depth-bfm.md) Stage 4
- [ICL 纵深](../../roadmap/depth-icl.md) 与示范上下文的区别
- [遥操作](../tasks/teleoperation.md)
- [Locomotion](../tasks/locomotion.md) — 动作跟踪中的全身移动与支撑技能
- [强化学习](../methods/reinforcement-learning.md) — ECHO-PRE 与残差策略的 PPO 训练基础

## 参考来源

- [arXiv v1 原文核对归档](../../sources/papers/echo_bfm_arxiv_2611_25778.md)
- [项目页核查](../../sources/sites/echo-bfm-project.md)
- [展示仓库说明](../../sources/repos/echo-bfm-website.md)
- [ECHO v2 PDF](https://arxiv.org/pdf/2611.25778v2)
- [训练源码核查](../../sources/repos/echo-training.md)
- [部署源码核查](../../sources/repos/echo-deploy.md)

## 推荐继续阅读

- [ECHO 官方项目页与演示](https://mwondering.github.io/echo-bfm/)
- [ECHO v2 PDF](https://arxiv.org/pdf/2611.25778)
- [BFM-Zero（不同目标条件化路线）](https://arxiv.org/abs/2511.04131)
