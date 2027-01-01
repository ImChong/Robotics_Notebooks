---
type: entity
project_id: agent2body
arxiv: "2612.43096"
tags: [paper, humanoid, robot-use-agent, whole-body-control, loco-manipulation, unitree-g1, simulation, codex]
status: complete
updated: 2027-01-01
summary: "Agent2Body 以短物理命令、按需视觉深度与动作回执把冻结的 CLI Agent 接到 SONIC 全身控制器，MuJoCo 234 项任务中 Astra 零任务训练完成 163 项。"
original:
  - ../../sources/papers/agent2body-arxiv-2612-43096.md
sources:
  - ../../sources/papers/agent2body-arxiv-2612-43096.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
  - ../tasks/loco-manipulation.md
  - ./nvidia-sonic.md
  - ./paper-locomanilab.md
---

# Agent2Body：让通用 CLI 智能体操作人形机器人 | Giving LLM Agents a Body

[论文 v1](https://arxiv.org/abs/2612.43096v1) · [全文](https://arxiv.org/pdf/2612.43096v1) · [论文声明的代码地址（当前不可访问）](https://github.com/yangong23/Agent2Body)

## 一句话定义

给通用 CLI Agent 提供可感知运动结果的全身体接口，在不新增任务策略训练的情况下复用已训练的 SONIC 控制器，用连续观察、短命令和反馈纠错完成移动操作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CLI | Command-Line Interface | 命令行交互 |
| LLM | Large Language Model | 大语言模型 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| WBC | Whole-Body Control | 全身控制 |
| RGB-D | Red Green Blue and Depth | 彩色及深度 |
| IMU | Inertial Measurement Unit | 惯性测量单元 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Yan Gong、Zheng Chu、Hari Mohan Pandey、Jingrui Hou |
| 机构 | Bournemouth University、University of Nottingham Ningbo China、Wuhan University |
| 版本 | arXiv v1，2026-12-27 |
| 平台 | MuJoCo / Unitree G1 双三指手 / LocoManiLab |
| 代码 | 论文给出 GitHub 地址，但 2027-01-01 实测 connector 404，源码与授权尚不能核查 |

## 为什么重要

Agent 能决定任务顺序、主动测距、修正动作，却无法以秒级思考稳定控制关节。把决策与高频 WBC 分开可复用软件 Agent 的通用推理能力，而不假设它直接兼任关节伺服器。关键是接口是否给足可观测、可纠错的物理结果。

## 方法与核心原理

- **Act：** 使用手部目标点（mm）、双手平移/旋转/闭合、步行/侧移/转向、躯干与头部等命令；Agent 决定手指还是抓取中心、允许身体协助与否。reach 在空间固定目标 $x^*$，每步用实测位置 $x_t$ 构造误差 $e_t=x^*-x_t$，把它转到骨盆轴后做有界目标增量 $s_{t+1}=s_t+\mathrm{clip}(\kappa R_te_t,-\bar{s},\bar{s})$。到达、不再收敛或超时终止并反馈；不是保证避碰的全局规划。
- **See：** 动作前中后的头部相机图、可回看同回合帧；RGB-D 对像素反投影 $x=dR_{cam}K^{-1}[u,v,1]^T+x_{cam}$，返回可见表面及与手之间的位移。参考坐标原点为双脚踝中点，轴前、左、上。RGB-only 用图像和编码器得到的手指位置作参照，必要时换视角。
- **Feel：** 实际位移、剩余误差、结束原因、关节极限与手指阻力信号。对同抓握命令 $c$，空手角度曲线与测量角度差 $\delta_f=\theta_f^{free}(c)-\theta_f$ 大于等于10度判阻，拇指与对侧指共同阻力提示夹持；边缘接触也可能产生信号，必须另看物体随手运动/脱离支撑。不是直接测量触觉力或力矩。
- **高低频分工：** 受冻结 CLI Agent 决策驱动的接口只执行命令、不自行规划任务或判断最终成功；遥操流（头/双腕位姿、步行及手指闭合）50 Hz 交已训练 SONIC，后者负责平衡和跟踪。任务成功由基准检查器独立判定；Agent 发出 stop 只是结束回合。每个命令通常0.5至数秒机器人时间，仿真在推理时暂停。

## 流程总览

```mermaid
flowchart TD
  I["任务文本与统一操作指南"] --> A["CLI Agent 冻结模型，逐步决策"]
  A --> P["Act：短物理命令"]
  P --> W["50 Hz 遥操作信号"]
  W --> C["预训练 SONIC 控制器"]
  C --> R["仿真 G1"]
  R --> F["See：图像与按需测距；Feel：动作回执"]
  F --> A
  A --> S["Agent 结束回合"]
  S --> E["独立基准成功判据"]
```

## 实验与评测

表2结果（每任务同初态单次尝试，100/123/11 三划分；包括 VLA 在内允许默认控制步数12倍，Agent限30min墙钟）。

| 模型 | 已见 100 | 未见任务 123 | 新场景 11 | 全部 234 |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra (Codex RGB-D) | 70 | 84 | 9 | 163（69.7%） |
| Astra-RGB | 62 | 61 | 7 | 130（55.6%） |
| GPT-6.1 Terra (Codex) | 39 | 56 | 5 | 100（42.7%） |
| DeepSeek-V4.1-Flash (OpenCode) | 35 | 34 | 3 | 72（30.8%） |
| XR-1 | 86 | 41 | 2 | 129（55.1%） |
| DM0.5 | 83 | 30 | 3 | 116 |
| GR00T N1.7 | 77 | 26 | 1 | 104 |
| π0.5 | 70 | 23 | 3 | 96 |

- Astra未见任务68.3% vs XR-1 33.3%，已见反而70% vs 86%；新场景仅11例。未见组合任务59/77 vs28/77，原子任务25/46 vs13/46。全部任务配对差71仅Astra成功、37仅XR-1成功，精确McNemar p=0.00138；123未见为53 vs10、p=3.38e-8，本次由 PDF 附录 D 独立复算。
- 134新任务及场景里四VLA均失败76项，Astra解决49项；其中抬升30cm任务仅2/19，13个失败已抬起物体但未满足高度和持续时间隐藏判据。深度版比RGB版多23未见任务成功（29正、6负），并非每个任务均受益。
- 163成功中113回合自标至少一次纠错，总420纠错；非随机消融证明。成功回合中位29运动命令、37s机器人时间、5min墙钟；仿真暂停等待推理，不能解释为5min实际安全执行。DeepSeek本地部署使用单机4张H200、vLLM，并非G1机载或普通8GB GPU。

## 工程实践

- 核对 LLM 接口物理单位、每拍增量与边界、相机内外参和坐标轴；分别报告命令周期、实际运动时长、残差与停止原因、端到端墙钟时间。明确是否包含推理空档。
- 真机上需要低层独立的速度/力限额、状态监测、超时、远程看护及硬急停，不能依赖 CLI stop；本论文未验证真机。不能把 50 Hz SONIC 输入频率误解为模型推理 50 Hz。
- 逐任务表的234×8布尔数据由 PDF 坐标提取并复算；所有分组与表2匹配，结果记录于[原文归档](../../sources/papers/agent2body-arxiv-2612-43096.md)。未独立运行模型或模拟器，未获取 Agent2Body 源码。

## 对比与局限

对比 VLA 优势来自新的任务推理、按需度量感知和回合内纠错；但已见任务成功率低于 XR-1，速度也不是实时闭环。VLA用示范训练，Agent借用预训练模型与训练好的SONIC，模型算力、感知条件、步数和墙钟均非完全同口径；本论文仅覆盖 MuJoCo 预设任务。四个 VLA 共有失败集是该评测的后验子集，不代表任意新任务。代码无法访问，未确认开源许可或可复现运行。

## 结论

通用 Agent 与机器人控制器可以通过统一的动作契约与物理回执组合。论文证明仿真任务的泛化潜力，不证明无训练控制器、真机成功、直接生成关节力矩或低延迟部署。

## 关联页面

- [Robot Agent Harness](../methods/robot-agent-harness.md) — 决策、动作契约和反馈闭环。
- [智能体工具接口](../methods/agent-tool-use-interface.md) — 物理参数及结果回执。
- [移动操作](../tasks/loco-manipulation.md) — 腿、躯干与手共同完成长任务。
- [SONIC](./nvidia-sonic.md) — 已训练的底层全身跟踪控制器。
- [LocoManiLab](./paper-locomanilab.md) — 234项仿真任务的独立验收。

## 参考来源

- [论文证据、代码可访问性和附录数据复算](../../sources/papers/agent2body-arxiv-2612-43096.md)

## 推荐继续阅读

- [LocoManiLab 原文](https://arxiv.org/abs/2610.30876)
- [SONIC 原文](https://arxiv.org/abs/2511.07820)
