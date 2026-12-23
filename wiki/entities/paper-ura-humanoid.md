---
type: entity
project_id: paper-ura-humanoid
arxiv: "2612.29055"
project: https://ura-humanoid.github.io/
status: complete
updated: 2026-12-23
tags: [paper, humanoid, whole-body-control, model-based-rl, sim2real, galbot, sdu, hku, zhongguancun-academy, sjtu, pku, tsinghua]
summary: "URA 用真实机器人日志校准跨机体可微世界模型，再在模型中反传更新目标机器人的动作跟踪策略。"
original: ../../sources/papers/ura-humanoid-arxiv-2612-29055.md
sources:
  - ../../sources/papers/ura-humanoid-arxiv-2612-29055.md
  - ../../sources/sites/ura-humanoid.md
related:
  - ../concepts/system-identification.md
  - ./paper-wmsysid.md
  - ./paper-humanoidndm.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/model-based-rl.md
  - ../concepts/bptt.md
  - ./nvidia-sonic.md
  - ./paper-matcha-humanoid.md
---

# URA：用分钟级真机数据适配人形动作跟踪 / URA: Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes

## 一句话定义

URA 用目标机器人的实测轨迹校准跨机体预训练的 WAV 动力学分支，再通过可微的模型内展开更新动作跟踪器。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| URA | Universal Real-World Adaptation | 统一的真机适配流程 |
| WAV | World–Action–Value | 预测动力学、输出控制动作和估计尾部回报的模型 |
| G-MPJPE | Global Mean Per-Joint Position Error | 全局坐标下的平均关节位置误差 |
| BC | Behavior Cloning | 外部跟踪器更新时用于锚定原策略 |

## 核心信息

| 条目 | 内容 |
| --- | --- |
| 论文 | URA: Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes，arXiv:2612.29055v2 |
| 机构 | 银河通用、山东大学、香港大学、北京中关村学院、上海交通大学、北京大学、清华大学、具身智能基础模型北京市重点实验室 |
| 作者 | Haozhe Jia、Yufan Zhou、Chunlin Peng、Youcheng Fan 为共同一作。Li Yi、He Wang 为通讯作者。完整名单见论文归档。 |

## 为什么重要

同一台 G1 磨损后，齿隙、摩擦或执行延迟会偏离预训练假设。URA 用实际反馈更新模型时不必逐一辨识这些参数，再只在短窗内利用梯度更新已有策略。

## 核心原理

- **预训练与隐式辨识。** WAV 是 World–Action–Value Transformer。W 根据动作和最多 50 步本体历史预测状态变化，A 输出关节位置目标，V 估计回报。标称机体描述符来自机器人规格，31 槽统一关节接口用掩码处理缺失关节。61 种机体、约 8,000 机器人小时的仿真预训练用 8 步预测损失及隐藏动力学量辅助监督，共同训练历史编码与动力学分支。
- **真机校准。** 采集目标机实测状态和命令，用多步预测误差拟合 W，关闭仿真中使用的隐藏参数监督。已见机体冻结历史和形态上下文，未见机体才微调上下文。校准产物是目标机的状态转移预测器，输出可供控制优化使用的动力学响应。
- **策略适配。** 从目标机实际访问过的状态出发，用已校准、此时固定的 W 展开 32 步。URA 用跟踪奖励和 V 的尾端回报更新策略并拟合价值函数。接 GEAR-SONIC 或 ScaleBFM 时，把其关节目标映射到统一接口，通过模型反传至可训练策略权重，并用行为克隆约束策略偏移。试次间机外更新，机载仅运行跟踪器。

## 流程总览

```mermaid
flowchart TD
  Sim["61 种仿真机体、重定向动作与随机化动力学"] --> Prior["预训练 WAV 世界、动作与价值分支"]
  Prior --> Fit["机外校准世界分支 W"]
  Track["目标机运行当前跟踪器"] --> Log["记录本体状态与关节命令"]
  Log -->|"多步预测监督"| Fit
  Log -->|"实际访问状态"| Roll["固定校准后的 W，展开 32 步"]
  Fit --> Roll
  Roll --> Update["跟踪奖励与价值估计，反传更新跟踪器"]
  Update -->|"下轮部署更新后的跟踪器"| Track
```

## 源码运行时序图

**不适用。** 官方公开仓库仅包含静态项目站点及演示资源，未提供 URA/WAV 训练、校准或控制部署入口。上图依据论文图 2 与 §3 绘制。见[项目页归档中的网站源码核查](../../sources/sites/ura-humanoid.md)。

## 实验与评测

| 证据 | 原文口径与边界 |
| --- | --- |
| 通用跟踪器：两台 G1、12 种设置 | 健康/老化各一台 29-DoF G1，GEAR-SONIC 和 ScaleBFM，各选三种采集条件之一：连续走路、LAFAN1、HumanTracker（每组约 5–10 分钟）。同一次上电内前后对比，10 个留出片段总长 148.9 秒（6 段走路及 4 段日常动作），每版本每段播放两次，测试时不更新。表 1 全局关节位置误差 G-MPJPE 相对降低 5–21%，不是每项指标或成功率都变好。 |
| 老化 G1：只用一条走路参考 | 261 秒 LAFAN1 walk1 参考来自不同受试者，不能把参考长度当成整个数据采集或更新时间。GEAR-SONIC 的 G-MPJPE 为 94.8→74.8 cm，ScaleBFM 为 56.6→44.5 cm，均约 −21%；后者局部 MPJPE 3.82→4.14 cm（约 +8%）。这不是用走路数据验证任意动作，留出集里也有六段步行。 |
| 高难舞蹈：专项跟踪器 | 表 1 †：同一台重度使用的 29-DoF G1、同一舞蹈，对照为同一个在仿真中为该舞蹈训练的专项跟踪器适配前版本。约 4 分钟实机轨迹用于适配，按同舞蹈评估，G-MPJPE 149→46.9 cm（相对下降 68.5%，表中约为 69%）。局部 MPJPE 4.87→4.62 cm、关节角 MAE 0.127→0.121 rad，均约降 5%。 |
| 动力学预测而非控制 | 作者实验页以固定指令比较每窗 32 步（0.64 秒）的腿部预测，12 个关节 RMSE 0.083→0.022 rad；6,385 个重叠窗口来自同一批次留出的 31 段，并用于验证及选检查点，不能当作独立真机控制试验。 |

**误差定义。** 按附录 B，G-MPJPE 对全局坐标中 14 个身体部位的位置误差取平均，骨盆位置与朝向由光学动捕提供。回放起点对齐参考与机器人的水平位置和朝向，离开动捕区后续播的片段重新对齐，因此指标包含各段内漂移。腿部预测 RMSE、局部姿态误差和完成率各有独立口径。

**硬件范围。** 附录 B 在相同 ScaleBFM 和 PD 增益下比较编码器与指令，老化机两侧腕俯仰读数超过 99% 的帧不变，腕偏航响应比健康机慢约 4–8 倍。软件降低腿部增益的 G1（图 S2）、戴头部道具的 G1、银河通用 ET1 舞蹈和实机 G1 后空翻（图 3）是另行报告的展示。图 5 的 70.9 秒完整舞蹈也是另一个动捕例子。实机后空翻未报告重复试验成功率。

**仿真范围。** 在 MuJoCo 和 Isaac Lab 中另测髋膝额外阻尼、多因素动力学偏移和敏捷技能。未见机体的一项对照使用单独在 72 种机体上预训练的 URA-HO，七种留出商用机体在 In-House 留出动作的平均成功率从 20.9% 提高至 54.9%。这些成功率来自仿真。

## 结论

URA 的实机证据表明，短时目标机日志可以校准控制所需的动力学响应，并改善已有跟踪器的全局位置跟踪。

1. 评估部署代价时分别记录实机轨迹、机外更新与回归验证，预算以具体控制器和更新轮次为准。
2. 通用跟踪器适配后复测留出动作，分别记录全局、局部、关节角误差与跌倒或重置情况。
3. 先检查模型在与策略展开长度相近的留出窗口上的预测误差，再检查更新策略的真实闭环表现。
4. 将同动作专项修复、留出动作迁移和跨机体仿真结果分别用于判断复现条件。

## 与其他工作对比

[MATCHA](./paper-matcha-humanoid.md) 冻结多个跟踪器、学习选择和参考回退；URA 则对一个跟踪器的权重做目标机适配。作者的磨损仿真消融中，ScaleBFM 不校准就用冻结世界模型更新，成功率从 70.7% 降至 65.4%，说明模型梯度也可能指错方向。

[系统辨识](../concepts/system-identification.md)中的参数化方法可交付可读的摩擦、惯量或增益估计。[WMsysID](./paper-wmsysid.md)显式估计摩擦与左右手负载并交给条件策略。URA 利用机体先验和本体历史拟合响应，再于试次间更新跟踪器。[HumanoidNDM](./paper-humanoidndm.md)同样以日志拟合可微动力学，采用解析跟踪目标与较长想象窗，URA 则使用跨机体预训练、短窗和价值引导，论文附录 J 在仿真中对照两者。

## 工程实践

论文的 **5–10 分钟**指每组通用跟踪器条件下的真机轨迹累计时长，专项舞蹈约 4 分钟也是采集口径。ScaleBFM 单轮更新另需 RTX 5090 上的 2–13 分钟，论文未给出该舞蹈的完整墙钟耗时，也未将预训练、部署与复测计入轨迹时长。URA 导出的 actor 在单 CPU 核上约 3.2 ms/步，此为推理耗时。真机控制周期为 20 ms。

## 局限

定量实机比较来自两台 G1。摩擦、间隙和迟滞变化可以共同影响响应，论文没有为该老化机逐项反演参数。长于 32 步的模型展开会积累误差，无全局定位时可重锚参考，论文真机全局误差仍以动捕测量。

截至 2026-12-23，公开资产包括论文、静态网站源码、视频回放与若干曲线和误差汇总。官方页面尚无算法实现、WAV 或 actor 权重、内部预训练数据及真机原始日志下载入口。这次入库基于文档核对。

## 关联页面

- [系统辨识](../concepts/system-identification.md) · [WMsysID](./paper-wmsysid.md) · [HumanoidNDM](./paper-humanoidndm.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md) · [Model-Based RL](../methods/model-based-rl.md) · [BPTT](../concepts/bptt.md) · [SONIC](./nvidia-sonic.md) · [MATCHA](./paper-matcha-humanoid.md)
- [Sim2Real 纵深](../../roadmap/depth-sim2real.md) · [行为基础模型纵深](../../roadmap/depth-bfm.md) · [跨本体迁移纵深](../../roadmap/depth-cross-embodiment.md)

## 参考来源

- [论文原文归档](../../sources/papers/ura-humanoid-arxiv-2612-29055.md)
- [官方项目页归档](../../sources/sites/ura-humanoid.md)

## 推荐继续阅读

- [arXiv v2 全文](https://arxiv.org/pdf/2612.29055v2) §3.2–3.4、表 1、附录 B 与 J。
- [作者实验页](https://ura-humanoid.github.io/lab.html#wav) 的 WAV 结构图与预测实验。
