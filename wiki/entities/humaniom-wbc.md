---
type: entity
project_id: humaniom-wbc
project: https://logosintelligence.ai/research/humaniom-wbc/
code: https://github.com/LogosIntelligenceLab/Humaniom-WBC
weights: https://huggingface.co/SuLvXiangXin/Humaniom-WBC-G1-v1.0
tags: [robotics, humanoid, whole-body-motion-tracking, model-based-rl, teleoperation]
status: complete
updated: 2026-12-31
summary: "Humaniom-WBC 用骨盆系末端误差与共享可微世界模型训练跟踪器；通过统一全身参考接口衔接流式重定向、风格规划、混合控制、VLA与同步采集。"
original:
  - ../../sources/sites/humaniom-wbc.md
sources:
  - ../../sources/sites/humaniom-wbc.md
  - ../../sources/repos/humaniom-wbc.md
  - ../../sources/repos/sim2real-workbench.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/teleoperation.md
  - ./openhumaniom.md
---

# Humaniom-WBC：面向人形机器人的高保真全身数据采集统一系统

## 一句话定义

统一全身参考动作的控制和数据标签，支持全身跟随、风格行走、混合控制和高层策略推理；共享低层跟踪器负责协调动作和平衡。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 根据参考及机器人状态执行身体跟踪 |
| SMR | Streaming Motion Retargeting | 因果 Transformer 流式人体到机器人运动重定向 |
| GMR | General Motion Retargeting | 几何运动重定向比较项 |
| NMR | Neural Motion Retargeting | 使用完整动作序列的神经重定向比较项 |
| PPO | Proximal Policy Optimization | 物理仿真滚动策略优化 |
| PD | Proportional–Derivative | 关节目标下的力矩伺服 |
| EMA | Exponential Moving Average | 公开跟踪策略的平滑参数权重 |
| ONNX | Open Neural Network Exchange | 发布 actor 的开放交换格式 |
| MCAP | MCAP Recording Container | Workbench 录制容器 |
| VLA | Vision–Language–Action | 上层任务策略的参考生成来源 |

## 为什么重要

遥操作模式切换时，单独录人体动作会漏掉规划器生成的脚步；只记实际角度又改变策略学习的目标。记录经过融合、实际发给控制器的参考和机器人实测反馈可以统一标签与控制契约，把轨迹生成与物理跟踪可分别诊断。

## 主要技术路线（核心机制）

```mermaid
flowchart LR
  A["人体动作流"] --> B["SMR/GMR 流式参考"]
  C["摇杆与2秒风格片段"] --> D["流匹配自回归风格规划"]
  B --> E["混合控制：上身+步态"]
  D --> E
  B --> F["唯一全身参考发布"]
  D --> F
  E --> F
  G["上层策略预测"] --> F
  F --> H["WBC：当前机器人状态与参考"]
  H --> I["输出身体关节目标"]
  I --> J["低层执行及实测状态"]
  J --> H
  F --> K["采集：参考标签"]
  J --> K
  L["头部及双腕相机"] --> K
  K --> M["MCAP / 时间戳对齐 / LeRobot"]
  M --> G
```

### 重定向与风格规划

SMR 用人体关键点位置、朝向与速度训练物理仿真专家，可靠轨迹监督 causal Transformer；实时使用当前及过去的人体数据，归一至 SMPL 模板，生成 G1 的关节角与骨盆参考。全局误差27mm（GMR77/NMR163）、相对根20mm（29/32）、骨盆末帧19mm（75/387）；关节超限0.01% vs0.00%，NMR使用完整序列，不能宣称全部指标第一。风格Planner编码2秒动作与速度控制，保留生成历史，条件流匹配逐段预测。

### 跟踪器训练

>1,000小时公开人体动作统一模板与重定向，调整小数据来源采样。骨盆坐标系的双腕、双踝位姿误差提供直接反馈；共享可微世界模型通过短预测反传更新策略，同时控制器与世界模型都有镜像一致性。作者四张L40S约1小时达到最终回报99%以上（非训练总时长、全库成功率或真机指标）。开源支持 PPO/SuperMimic，G1/R1/H2/RP1 四机各自配置，稠密为 pelvis + 关节角，稀疏为骨盆+双腕+双踝；两者都用全量参考训练，critic可用额外状态。SuperMimic默认每次迭代采集一个物理控制步、训练世界模型，热启后32想象步更新 actor；PPO 每迭代32步。训练默认每GPU4096环境，4k PPO或24k SuperMimic迭代，HF发布G1 Dense EMA实际训练60k迭代。

### G1 公开 ONNX 接口

| 分组 | 维度 | 构成 |
|---|---:|---|
| policy | 535 | 7帧 IMU角速3、投影重力3、关节角29及关节速度29；最近3步29维先前动作 |
| command | 304 | 8参考偏移帧×(局部根位置3 + 根朝向6 + 关节角29) |
| feedback | 288 | 8参考偏移帧×4末端×(位置3 + 朝向6) |
| 输出 action | 29 | 每关节目标角偏移，按配置 scale/default 转换 |

参考帧偏移 −8/−4/−2/0/1/2/3/4（越界复制端点），历史取0/1/2/3/4/8/16；无力矩输入的 actor。总维1127是三组相加，公开 EMA ONNX 实际三个无batch输入，并非单个拼接向量。Sparse G1 总1183（360参考 +535 +288），不能用 Dense ONNX 输入代替。策略周期20ms（50Hz），源码 eval_sim2real MuJoCo 积分5ms（200Hz、decimation4）；Workbench 和上层独立部署的频率不可直接套用。

独立下载固定HF模型、YAML，核对 3 输入/1输出后 ORT CPU 8/8 组合成观察输出均为有限29维值。未运行 MotionDecode 整库或真机，不代表跟踪成功。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant H as 人体 / Planner / VLA
  participant R as robot_reference node.cpp
  participant W as robot_wbc node.cpp
  participant P as RobotIO / Simulator
  participant D as episode_recorder
  participant E as lerobot_convert.py
  H->>R: 选定参考来源与控制模式
  R->>W: /robot/reference
  P-->>W: 测量状态
  W->>P: 关节目标
  R->>D: 参考与时间戳
  W->>D: 状态、实际动作及控制状态
  P->>D: 设备反馈和相机流
  D->>E: MCAP 回读
  E-->>E: 30 Hz 时间对齐与有效性检查
```

训练入口 `scripts.wbc_supermimic.train` → `scripts._train_common.train` → `SuperMimic` 算法；导出 `scripts.wbc.export` → YAML+ONNX，CPU评估 `scripts.wbc.eval_sim2real`。部署/录制图来自配套固定 Workbench 源码，训练 repo 与部署 repo 区分。

## 实验与评测

| 协议 | 完整完成 | 身体位置/朝向 | 腕位置/朝向 | 根终点误差 | 回报 / 进度 |
|---|---:|---|---|---|---|
| 默认128移动/操作 | 128/128 | 23.36mm /0.0722rad | 16.88mm /0.0504rad | 0.347m | 1.9219 /100% |
| 完整228四类 | 220/228 (~96.49%) | 36.27mm /0.1242rad | 16.88mm /0.0504rad | 0.347m | 1.8269 /99.00% |

来源博客表和 HF 卡：四组等权（非按 clip 数混算）；身体、腕误差算前先对齐 pelvis 水平位置与航向；腕仅移动和操作，根终点仅移动。完整九控制器对照中七项本地报告最佳；默认集 PartyMimic 回报1.9223和朝向0.0700优于本方法。99%进度不是99%完整完成，实机示范为取书、深蹲、半跪、混合和人工接管，未报告同协议真实机器人整库成功率。

## 工程实践

Sim2real Workbench 默认 GMR + MimicLite v1.1，切换 Humaniom-WBC profile 需要匹配 ONNX/YAML；所有 G1 跟踪配置还需要 Velocity。SMR和MotionPlanner另有公开HF入口，不包含在源代码分发里。部署与训练权重分别编号。Recorder保存 /robot/reference、/robot/action、控制状态、相机和实测状态，export.yaml 默认30Hz、max_age_s0.2，action 由参考 joints/root/hand 组装，而不是 /lowcmd；实测反馈另存，腕相机缺失有标志。对录制、下游训练、真实控制和导出分别检查时间基准、坐标和关节名，避免旧参考、无效视角、不同控制模式标记被误当完整监督。

## 局限与风险

正式论文尚待发布，目前根据完整技术博客及开源实施。独立执行的是实际ONNX合成输入，不是物理闭环或实机复现。公开 G1 checkpoint 在 HF 未标明具体权重许可证，代码为 Apache-2.0；第三方模型、数据与工具各有许可。>1,000h作者训练集与公开 PartyMimic ~41h 可用示例配方不同。上层 OpenHumaniom 的公开 G1 两机指南采用特定 LogosDeploy v1.3；Workbench 默认不同 tracker，不能无校验互换。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [遥操作](../tasks/teleoperation.md)
- [OpenHumaniom](./openhumaniom.md)
- [BFM 纵深路线](../../roadmap/depth-bfm.md)
- [遥操作纵深路线](../../roadmap/depth-teleoperation.md)

## 参考来源

- [Humaniom-WBC 技术博客核读](../../sources/sites/humaniom-wbc.md)
- [Humaniom-WBC 训练源码与权重](../../sources/repos/humaniom-wbc.md)
- [Sim2real Workbench 源码](../../sources/repos/sim2real-workbench.md)
- [G1 EMA 模型卡](https://huggingface.co/SuLvXiangXin/Humaniom-WBC-G1-v1.0)

## 推荐继续阅读

- [官方中文博客](https://logosintelligence.ai/research/humaniom-wbc/zh/)
- [固定版训练算法与环境](https://github.com/LogosIntelligenceLab/Humaniom-WBC/blob/ed1ca540e17597fd6f57db695667f6a064586ae9/docs/algorithm.md)
