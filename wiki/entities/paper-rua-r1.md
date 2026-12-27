---
type: entity
project_id: rua-r1
arxiv: "2612.41437"
project: https://rua-r1.github.io/
code: https://github.com/RLinf/RLinf/tree/reproduce/rua-r1
code_scope: reproduce/rua-r1
project_distinction: 独立论文 RUA-R1 的异构物理仿真 RUA 复现分支（配套 RPent），不同于 RLinf 一般训练框架与其他专用论文配方。
weights: https://huggingface.co/RLinf/RUA-R1
status: complete
updated: 2026-12-27
tags: [paper, robotics, rl, tsinghua, striding-ai, infinigence, scu, xjtu, nju, hust, sdu, pku]
summary: "利用原生三维工具、分离异步组策略优化及平衡的异构仿真调度，把通用 VLM 训练为可零样本迁移的机器人使用代理。"
original:
  - ../../sources/papers/rua-r1-arxiv-2612-41437.md
sources:
  - ../../sources/papers/rua-r1-arxiv-2612-41437.md
  - ../../sources/sites/rua-r1.md
  - ../../sources/repos/rua-r1-reproduction.md
  - ../../sources/models/rua-r1.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-planning-feedback.md
  - ../methods/reinforcement-learning.md
  - ./paper-aurorua.md
---

# RUA-R1：在异构仿真器中扩展机器人使用代理强化学习 / RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

## 一句话定义

以共享三维感知和动作工具为接口，在多种真实差异的物理仿真器中用任务结果进行在线 RL，联合学习什么时候测量、什么时候运动以及如何恢复失误。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过工具调用观察、控制机器人、读取结果并重新决策 |
| DAGPO | Decoupled Asynchronous Group Policy Optimization | 分离异步组策略优化 |
| TCP | Tool Center Point | 末端目标参考点，此处为夹爪内侧接触中心 |
| OOD | Out-of-Distribution | 分布外环境和任务 |
| TIS | Truncated Importance Sampling | 截断重要性采样，控制异步采样与重新评分的概率比 |

## 为什么重要

继续在同一场景采大量经验可能只是记住相机和桌面的二维捷径。真实硬件改变安装外参、夹爪和可达范围，必须能主动查询度量几何并根据真实执行反馈修正动作。此工作把模型优化、接口语义和异构系统有效样本配比作为同一个问题，而非只扩展计算量。

## 核心信息

| 维度 | 信息 |
| --- | --- |
| 机构 | 清华大学、Striding AI、无问芯穹、四川大学、西安交通大学、南京大学、华中科技大学、山东大学、北京大学 |
| 作者 | Zhexuan Xu、Yuchen Yan（共同一作），Chao Yu、Yu Wang（通讯），等 |
| 论文版本 | [arXiv:2612.41437v1](https://arxiv.org/abs/2612.41437v1)，2026-12-24 |
| 基座 | Qwen3.8-27B；冻结 SAM 3 服务提供语义分割，未进行示范轨迹 SFT |
| 公开实现 | RLinf / RPent 的 reproduce/rua-r1 分支与两阶段 Hugging Face 权重；未实跑 |

## 核心原理与流程总览

```mermaid
flowchart TD
    T["任务与初始锚定观测"] --> P["Qwen3.8-27B 单轮推理"]
    P --> Q{"一次合法工具调用"}
    Q --> V["只读 RGB-D 查询与 SAM 3"]
    Q --> A["最多四个顺序动作原语"]
    V --> O["基坐标三维度量与观测"]
    A --> O
    O --> C["历史压缩及反馈"]
    C --> P
    O --> R["异构仿真任务评分"]
    R --> B["有效组过滤与每池动态配额"]
    B --> D["DAGPO 三策略异步纠正"]
    D --> P
```

### RUA-Harness：原生空间与动作接口

| 接口 | 语义（论文 §2、附录 A/D） |
| --- | --- |
| `view_env` | 刷新 RGB，不推进仿真；初始视角已预置 |
| `segment` | SAM 3 查询文本或像素，利用已标定 RGB-D 将 mask 投到统一坐标，返回 mask id、中心中位数、95% 顶高、5–95% 尺寸和 xy 主轴角 |
| `back_project` | 根据像素、框或已有 mask 查询深度反投影，可限定高度范围 |
| `execute_actions` | 最多顺序执行 4 个 `move_to` / `set_gripper`，RoboPaint 为 16；若 move_to partial/error 立即停止，夹爪正常接触导致 partial 则可继续提升；返回实测位姿、状态、残差、选择性观测 |
| 坐标与本体 | 单臂安装基座或双臂基座中点为原点，+X 前、+Y 左、+Z 上；位置 cm、固定轴 RPY rad；TCP 内侧抓取中心，夹爪归一化开度 0–1 另附实际 mm |
| 上下文 | 训练 65,536-token 窗口（48k 触发压缩），40 turns；部署 131,072（115k 压缩），100 turns，一次仅一个工具调用；8,192 单轮生成上限 |

四动作块是高层有边界的串行工具调用，不同于 VLA 连续时序动作张量；真机底层仍依赖本体控制/IK、RGB-D 标定，论文表 1 以 10 Hz Slerp 阻抗/关节伺服描述真机接口，不等同于模型 token 速度或实时电机环。并非以闭眼的固定轨迹执行整项任务。

### DAGPO 与 RUA-Infra：让慢仿真器也有训练信号

- 基础阶段 1–65 更新：LIBERO、RoboLab-120、ManiSkill 3、Meta-World、RoboPaint；阶段 66–200 追加 RoboTwin 2.0、RoboDojo，**共 332 任务、13,890 场景、7 个训练模拟器、5 引擎、10 本体**。Harness 评测支持第八模拟器及 11 本体，不是全部参与训练。
- 8 次同任务采样为一组；仅当原始物理任务分有方差才保留（失败组不因格式罚分差异制造假优势）。塑形奖励包含长度约束，减组均值不除组标准差。异步行为策略、更新前重算的锚策略、当前策略分开，TIS 上限 2、可信比范围 [0.2, 5.0]、PPO 非对称 clip 0.20/0.28；用过滤前有效 token 分母，避免少量幸存 token 被放大。
- Frontier EMA 关注任务成功率 0.10–0.85，已掌握桶权重 0.15，低成功率但尚未长期全败桶 0.45，持续全败 0.10；附录以自归一化逆概率加权估算总体学习进展，训练样本原始均分并非无偏能力估计。
- 训练总算力 11,000 H100 GPU-hours（包含仿真池）；每个更新有效 128 组×8 轨迹，200 步。actor/rollout 在 RL GPU 时间复用，但物理池保持独立常驻；完成单 episode 就可释放资源，快速池的 ready-buffer 达到 1.3×配额上限时暂停新任务，确保有效 batch 中慢池也有组配额。
- 论文命题 1 只在有效 batch 的跨域二维捷径最小风险高于主动三维感知误差加推理成本时有严格支配关系；若过滤后快速池主导，异构训练仍可能退化为单域捷径，不构成一般的数学泛化保证。

## 评测与对比

### 仿真与控制变量

| 口径 | 结果（作者报告） |
| --- | --- |
| 主表四基准宏平均 | 基座直接 EEF 4.1%，同基座使用 Harness 19.9%，Stage1 70.8%，Stage2 80.0%；LIBERO 89.0%、LIBERO-PRO 88.3%、RoboLab-120 66.7%、RoboTwin 2.0 75.9% |
| 未参与训练的 RoboUniverse（200 episodes） | 基座 10.5%，Stage1 23%，Stage2 34%；单臂 48%、双臂 20% |
| 难基准 | RoboDojo 13.7%，RoboPaint 42.0 为图像相似度（非 SR）；Stage2 RoboLab 比 Stage1 67.9% 略低 |
| 受控实验表 4 | 1/2/5 池同接口、同 LIBERO G/S/O 任务与固定有效 batch，1/2 池 65 步，5 池 78 步匹配 ID 高成功收敛；ID→OOD 匹配分组差 −6.4 / −1.2 / −0.7 pp，7 池 +2.0pp（同时改变课程与步数） |
| 目标样本效率 | 匹配 LIBERO 85% 训练成功率，目标域从约 57.3k 减至 24.9k episodes；约 2.3 倍样本效率，不是整体 GPU 时间提速 |
| 理解与推理效率 | LIBERO-PRO 442 tokens/turn、10.1k/episode，对 PEAR-27B 2,879 / 47.0k（不同原生 256k 上下文协议）；7 项通用基准平均 81.96% 对基座 81.82% |
| 同 checkpoint 部署预算 | K=1 78.3%、K=2 77.3%、K=4 88.3%；K=4 下 64k/40轮 74.0%，128k/100轮 88.3%，额外任务时延必须纳入验收 |

官网更正的 Lento 对照为四套均值 73.5% 和其所评测两个 LIBERO-PRO 子集 81.3%；正文表 2 列的是 70.3% 和 76.7%，协议不同的数字不能直接替代整套 LIBERO-PRO。RoboDojo 显著低于其他基准，不应把均值解释为各任务均可靠。标准 LIBERO 的公开评测 manifest 标出 seeds 40–44，与新版 0–39 训练切分不重叠，但旧训练池（论文附录 B 记 0–49）包含所见 suite 的相同初始状态；因此普通 LIBERO 是近分布对照，不宣称所有初始状态严格未见。LIBERO-PRO 的额外扰动仍单独评价。

### 真机迁移（不使用真机示范或任务专用仿真微调）

作者展示单臂/双臂 Franka FR3、双臂 ARX X5、单臂 YAM 共 12 个任务，包括魔方、挂杯、套笔帽、六层积木、插孔等。仅以下三个项目量化，不是 12 项任务全量统计：

| 任务 | Qwen3.8-27B | RUA-R1 | GPT-6 Astra |
| --- | --- | --- | --- |
| 抽屉（各 10 次） | 3/10 | 8/10 | 9/10 |
| 套杯（各 10 次） | 2/10 | 10/10 | 10/10 |
| 黄物体放绿盘（各 3 次，全部成功） | 96.0 s | 67.5 s | 207.3 s |

黄物体任务端到端速度约 3.1× 优于 Astra；不是所有任务以及机器人每周期控制频率的加速倍数。结果均未经本库独立完成真机试验。

## 结论

**异构经验、统一物理接口和有效 batch 平衡必须配套，否则大量 RL 交互可能只强化单场景捷径。**

1. 更换本体优先校验基坐标和夹爪 TCP、相机内外参和单位；用相同实体的反投影和实测末端对照。
2. 比较不同训练环境时固定同一目标任务、有效组数和更新预算；单独报告 7 池课程扩展与预算同时变化。
3. 监控各池有效组通过率与配额、policy-version lag；仅统计发出的 rollout 不能确认实际优化分布。
4. 分开记录感知工具延迟、模型推理、执行和恢复；给较大交互预算不代表实时控制频率提升。
5. 验收未见模拟器/真机时保留独立固定任务和分母，区分展示、仿真、原文量化以及自身复现结果。

## 工程实践与开源

2026-12-27 已核对公开 [RLinf 训练分支](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1)、[RPent 仿真/部署分支](https://github.com/RLinf/RPent/tree/reproduce/rua-r1)、[模型](https://huggingface.co/RLinf/RUA-R1)；固定版本和代码入口见[源码归档](../../sources/repos/rua-r1-reproduction.md)。训练 README 提供 4B 两步验证、27B 双阶段的 128 RL GPU 配置；HF BF16 18 分片约 54.7 GB，尚不包含推理额外显存。单张消费卡不应假设可直接运行。代码含 Franka/ARX 真机入口，YAM 独立运行入口未核实。未实际 GPU 重训或真机运行。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant S as RPent deploy serve
    participant T as RLinf train.py
    participant R as RPentAsyncGRPORunner
    participant A as RPentAgentLoopWorker
    participant E as SimPoolClient and simulator
    participant M as SGLang rollout worker
    participant B as RolloutBufferWorker and actor
    S->>E: Start persistent simulator pool
    T->>R: Hydra config and worker groups
    R->>A: Dispatch rollout work
    A->>E: open_session
    loop Single-tool closed-loop turn
        A->>M: Sample turn from current context
        M-->>A: Parse model tool decision
        A->>E: execute or execute_batch
        E-->>A: Observations and action feedback
    end
    A->>E: Grade and close session
    A-->>B: Completed rollout outcome
    B-->>R: Balanced update batch
    R->>B: Pause rollout and update actor
    R->>M: Synchronize weights and resume
```

图对齐 `examples/agent/rpent/train.py`、`rlinf/runners/rpent_runner.py`、`rlinf/agents/rpent/agent_loop.py` 和 RPent `robots/rl/protocol/sim_client.py` 真实入口，调度队列细节按论文简化。单独评测 `robots/rl/eval/rollout/rollout.py`，真机入口需对应校准及设备服务。

## 局限与风险

夹爪和刚体臂的 TCP 接口尚不适用于通用多指灵巧手、全身人形或柔顺力控；未形成可在任意场景自主生成任务和验证器的系统；VLM 多轮推理仍慢于专用 VLA。仿真奖励/成组过滤、工具服务本身是训练前提。量化真机比较少，项目演示不替代完整稳定性、安全性验收。

## 关联页面

- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [Agent 规划与反馈闭环](../methods/agent-planning-feedback.md)
- [强化学习](../methods/reinforcement-learning.md)
- [AuroRUA](./paper-aurorua.md)：后者失败轨迹回放再监督微调，与 RUA-R1 的在线 RL 路线对照。
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [原文及附录](../../sources/papers/rua-r1-arxiv-2612-41437.md)
- [官方项目页](../../sources/sites/rua-r1.md)
- [公开双仓源码](../../sources/repos/rua-r1-reproduction.md)
- [模型公开记录](../../sources/models/rua-r1.md)

## 推荐继续阅读

- [原文 §3 与附录 E](https://arxiv.org/html/2612.41437v1)：异构性命题与有效 batch 的作用。
- [RLinf 训练分支](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1/examples/agent/rpent)：从配置值到真实算力规模。
