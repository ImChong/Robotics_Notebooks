---
type: entity
project_id: holosoma-tracker
project: https://amazon-far.github.io/holosoma-tracker/
code: https://github.com/amazon-far/holosoma/tree/release/holosoma-tracker
code_scope: "release/holosoma-tracker 分支的 src/holosoma_tracker/、对应部署和评测"
project_distinction: "独立技术报告：用同一协议比较 29 DoF G1 的局部与世界系跟踪，不是 Holosoma 通用框架总览。"
tags: [paper, humanoid, whole-body-tracking, motion-retargeting, loco-manipulation, unitree-g1, amazon-far]
status: complete
updated: 2026-12-01
summary: "Amazon FAR 的 Unitree G1 全身跟踪器：Local 用局部姿态跟踪做遥操作与低层控制，Global 引入根世界位姿，降低长程根漂移。含训练、部署、评测入口及 ONNX 检查点。"
original: ../../sources/papers/holosoma-tracker.md
sources:
  - ../../sources/papers/holosoma-tracker.md
  - ../../sources/sites/holosoma-tracker.md
  - ../../sources/repos/holosoma-tracker.md
related:
  - ./holosoma.md
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/teleoperation.md
  - ../tasks/loco-manipulation.md
---

# Holosoma-Tracker：可复现的 G1 局部与世界系全身跟踪 / Holosoma-Tracker: Open, Reproducible, and Deployable Humanoid Whole-body Tracking

## 一句话定义

让低层策略在 29 自由度 G1 上执行人体重定向参考：Local 跟随相对姿态并由人或上层修正位移；Global 用世界系根定位闭环减小漂移，适合跨空间回放。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 正式跟踪器的训练方法 |
| PD | Proportional–Derivative | 将关节位置目标转换为控制力矩 |
| VLA | Vision–Language–Action | 可在上层生成动作参考的策略类别 |
| MoCap | Motion Capture | Global 的外部根位置来源 |
| IMU | Inertial Measurement Unit | 提供姿态，与 LiDAR 一同做里程估计 |
| ONNX | Open Neural Network Exchange | 含部署合约的模型文件 |

## 为什么重要

相对骨盆的关节或腕误差小，不代表机器人能走到同一个世界坐标。有人看着并实时纠偏时，可以不引入世界定位；无人回放或策略分块执行时，根漂移会传到腕部和物体摆放，即使单步姿态仍跟得很准。

| 项目 | 内容 |
|---|---|
| 机构 | 亚马逊（Amazon）Frontier AI & Robotics |
| 本体 | Unitree G1，29 DoF，Model 15 |
| 发布版本 | Local、Global MoCap、Global Super Odometry，另有实验 FastSAC |
| 参考与策略频率 | 50 Hz，使用 0.16 s 的前视窗口；这不是相机到执行的端到端时延 |

## 核心原理

1. **动作数据。** Local 用约 17.5 万个 50 Hz G1 片段、约 850 小时（含左右镜像），来自 Bones-seed、HiPHI、AMASS、100STYLE、OMOMO。HiPHI 用 GMR 碰撞感知 IK、SoMA 回退、平滑和修复，之后按落地接触、自碰撞、限位及运动合理性逐片段筛选；35,252 个含镜像片段保留 30,652 个。
2. **Local（§3.1–3.3）。** 编码器把参考关节位置、速度和相对骨盆姿态压成 64 维连续潜变量，动作解码器再结合稀疏采样的本体历史。策略以 50 Hz 输出相对默认姿态的 29 维目标偏移，由 PD 驱动；策略本身不观测根世界位置，训练却仍有根位姿和全局速度等奖励项。
3. **Global（§3.4）。** 密集参考增加相对根平移，本体状态增加根线速度，编码/解码器使用 Transformer，训练引入世界坐标奖励和显式 PD 力矩。先用真值根状态训练，再为 LiDAR-IMU 里程计做有噪定位微调；该检查点有 pose-validity 输入，可在无根位姿模式下做局部跟踪。报告研究了稀疏关键点指令，当前公开推理只提供密集模式。

```mermaid
flowchart LR
  data["公共人体动作"] --> retarget["重定向与质量筛选"]
  retarget --> reference["50 Hz G1 参考"]
  online["遥操作或上层策略"] --> reference
  reference --> local["Local：局部参考编码"]
  reference --> globalp["Global：根位置和全身参考编码"]
  sensor["MoCap 或 LiDAR-IMU：根位姿"] --> globalp
  local --> actor["参考 latent 与本体历史解码"]
  globalp --> actor
  actor --> command["29 关节目标 → PD → G1"]
  command -->|本体反馈| actor
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Entry as run_policy.py
  participant Runner as NativeTrackerRunner
  participant Input as 参考 NPZ 和 RootSource
  participant Core as 原生 HolosomaTrackerPolicy
  participant Plant as G1 SDK 或 MuJoCo 桥
  Entry->>Runner: 选择 Local 或 Global preset，加载模型
  Runner->>Core: 通过 ONNX 元数据读取部署合约
  Core-->>Runner: 返回前视偏移、参考字段与关节映射
  loop 每个 50 Hz 控制周期
    Runner->>Input: 取前视帧；Global 读取根位置和线速度
    Plant-->>Runner: 返回本体状态
    Runner->>Core: 提交参考窗口与当前状态
    Core->>Core: 拼装观测，执行 ONNX 推理并映射动作
    Core-->>Runner: 返回关节目标及增益
    Runner->>Plant: 下发关节目标，由 PD 执行
  end
```

时序图对应发布分支自带的参考片段工作流，不把报告现场的完整 PICO 采集、Super Odometry 搭建或五点推理画成一条现成命令。

## 工程实践

| 场景 | 如何选与验收 |
|---|---|
| 多人遥操或 VLA/S1 下层 | 优先试 Local；记录指令与实测轨迹，分别核对前视长度、通信延迟、跟踪误差和任务成功率。 |
| 世界系录制／回放 | 先用 Global MoCap 建基线；改用里程计时，复核传感器到骨盆外参、时间同步、根状态可用性、漂移和任务终态。不要把微调模型的无位姿模式视为在线断流必然无缝；官方带根位姿的 runner 会对陈旧样本触发故障。 |
| 仿真优先 | 由发布分支的 Model 15 MuJoCo 入口开始，Global 仿真要打开 odometry，并核对仿真是否维持实时；ONNX 元数据决定关节顺序、PD 参数及历史初始化。 |
| 开放与复现 | [Release](https://github.com/amazon-far/holosoma/releases/tag/holosoma-tracker-v1.0) 实际有 4 个 ONNX，GitHub 资产摘要与模型卡一致；代码 Apache-2.0，权重许可在模型卡仍待公布。仿真工具可复测所列发布模型，完整真机协议、上游语料许可需另核。 |

## 评测结果

作者报告，未独立运行：

| 试验 | 结果与口径 |
|---|---|
| MotionDecode Locomotion-80，MuJoCo | Local 局部腕误差 27.48 mm，Global（仿真真值根状态）33.24 mm；终点根误差分别 0.749 m 和 0.030 m，完成率均 100%。 |
| MotionDecode Manipulation-48 | Local 和 Global 的局部腕误差分别为 41.88 mm、32.41 mm；方向与 locomotion 不同。 |
| HumanTracker 2,500 片段 | Local 完成 90.3%，Global 密集模式 82.9%。低位置误差不能替代完成率。 |
| 真机 G1，四段参考重放 | Local、Global MoCap、Global Super Odometry 的全程平均根误差分别为 0.59、0.06、0.13 m；终点为 1.15、0.06、0.12 m。局部腕位置误差分别 33.0、32.9、36.0 mm，Global 的腕向误差更小。 |
| 真机遥操作，四名操作者 | Local 跪取、双手分拣、四罐依次放置成功率为 72.6%、77.2%、85.2%，均为该对照最高，但不在所有任务上最快。 |
| 实验训练配方 | Local 约 6,000 L40S GPU-hours；单卡 MuJoCo Warp SuperMimic 约 36 GPU-hours，MD-168 身体误差更低但 HumanTracker 完成率仅 84.9%。 |

### 与其他工作对比

- **对 SONIC v1.1：** 四段真机重放的平均根误差为 0.65 m，Local 的 0.59 m 接近该基线；明显的根漂移差异主要出现在带位置反馈的 Global。报告中的 SONIC 同时有 G1 关节与人体 SMPL 两种遥操作接口，比较时不要混读前视和输入。
- **对 Humanoid-GPT：** HumanTracker 上两者完成率相近（Local 90.3%、Humanoid-GPT 90.7%）；后者关节误差更低、人类相似性评分更高。不要以单套数据中某项最优指标代替应用选型。

## 结论

这项工作的部署价值，是把低延迟局部跟踪与需定位的世界系跟踪分开，再对两者用独立指标验收。

- 有人或上层策略纠偏时，Local 省去外部世界定位；跨房间重放或运动块内部不能纠偏时，优先验证 Global。
- 不要把世界根漂移、局部腕误差与物体最终放置误差合成一个精度数字。
- 复现先锁本体、合约与评测版本；同时报告全程和终点漂移、腕姿及完成率，不只统计跌倒前的跟踪误差。
- FastSAC 和 SuperMimic 可作为训练成本对照，不宜用单个仿真分数代替真机验收。

## 局限与风险

真机漂移表只覆盖四段参考，只有一个外部基线 SONIC v1.1。官网约 1 cm 放置误差是固定布置演示，不能外推为一般腕定位精度。训练数据和方法同时变化，不可把收益全归给结构；Global 对估计误差敏感，Local 在高速、趴地等动作上仍可能失败。跟踪器不验证在线参考的碰撞可行性，真机前应先做仿真、限位与独立停机验证。

## 关联页面

- [Holosoma 通用训练部署框架](./holosoma.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [遥操作](../tasks/teleoperation.md) · [移动操作](../tasks/loco-manipulation.md)
- [SONIC](./nvidia-sonic.md) · [SuperMimic](./paper-supermimic.md) · [HumanTracker](./paper-humantracker.md)
- [移动操作纵深 Stage 3](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [技术报告全文归档](../../sources/papers/holosoma-tracker.md)
- [Amazon FAR 项目页归档](../../sources/sites/holosoma-tracker.md)
- [固定源码与发布核查](../../sources/repos/holosoma-tracker.md)

## 推荐继续阅读

- [官方报告：§3 追踪接口、§7 真机、附录 A/G/K 评测与消融](https://amazon-far.github.io/holosoma-tracker/Holosoma_Whole_Body_Controller.pdf)
- [官方 sim-to-sim 部署指南](https://github.com/amazon-far/holosoma/blob/c4083a5570043a9bcef728a276fd0df322bd7480/src/holosoma_inference/docs/workflows/sim-to-sim-holosoma-tracker.md)
