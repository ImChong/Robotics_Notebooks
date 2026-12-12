---
type: entity
project_id: instanttrack
project: https://huy-quang-dao.github.io/instantTrack/
code: https://github.com/Huy-Quang-Dao/instantTrack
tags: [humanoid, motion-tracking, world-model, reinforcement-learning, mujoco, unitree-g1]
status: complete
updated: 2026-12-12
summary: "InstantTrack 用可微世界模型、难例重采样与 CUDA 流并行加速 G1 全身动作跟踪；v1.4 的 2.74 分钟是 15 个种子的同集仿真达标均值，不是独立泛化或真机结果。"
original:
  - ../../sources/repos/instanttrack.md
related:
  - ./paper-instanttrack-real-robot.md
  - ./blinkmimic.md
  - ./paper-supermimic.md
  - ./instantamp.md
  - ../methods/model-based-rl.md
  - ../concepts/whole-body-control.md
  - ../tasks/humanoid-locomotion.md
sources:
  - ../../sources/repos/instanttrack.md
  - ../../sources/sites/instanttrack.md
---

# InstantTrack：单卡加速 G1 全身动作跟踪 | Fast Whole-Body Motion Tracking for Unitree G1 on One GPU

## 一句话定义

InstantTrack 是 Huy Quang Dao 的开源工程：在并行仿真中采集 G1 状态转移，训练可微动力学模型，再从短时想象轨迹反传梯度，学习跟踪参考动作的单一全身策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| EMA | Exponential Moving Average | 对策略权重做指数移动平均 |
| WM | World Model | 预测机器人状态如何随动作改变 |
| BPTT | Backpropagation Through Time | 经过多步模型转移反传策略梯度 |
| FK | Forward Kinematics | 由关节姿态求身体各部位的位置 |
| ONNX | Open Neural Network Exchange | 策略导出格式，不等同于可部署整套控制栈 |

## 为什么重要

[人形运动控制](../tasks/humanoid-locomotion.md) 的参考跟踪器能否快速迭代，取决于仿真采集、模型更新、策略反传及难动作评测的总成本。InstantTrack 的公开日志能分辨是每秒迭代数上升，还是需要的迭代本身减少；短期回报也不等同于脚滑、根漂移或接触一致度。

## 核心原理

1. 4096 个 mjlab / MuJoCo Warp 环境采集转移，[基于模型的强化学习](../methods/model-based-rl.md) 在 32 步想象轨迹上优化策略，并用 critic 估计尾部回报。梯度经过学习到的动力学，不是对仿真器求导。
2. v1.3 纳入 [BlinkMimic](./blinkmimic.md) 的半隐式模型、左右镜像增强、可捕获 Muon 和评估引导重置。动作以**下一帧参考关节位姿**为基底叠加残差；采集与世界模型更新用独立 CUDA 流。
3. v1.4 把仅由参考动作决定的未来目标一次批量编码，另将 critic 和探针扫评移出主流。策略使用迭代开始时的模型快照，critic bootstrap 可能晚一个更新轮；异步采集的数据下一轮进缓冲。主动探针每轮扫 1489 个区段中的 372 个，兼顾近期失败与久未探测区段，**不同于离线全量检查点评估**。

```mermaid
flowchart LR
  R["参考动作与目标编码"] --> S["MuJoCo Warp 并行仿真"]
  P["全身策略"] --> S
  S --> B["转移缓冲"]
  B --> W["学习可微动力学"]
  W --> I["32 步想象轨迹"]
  R --> I
  I --> U["BPTT 与 critic 更新"]
  U --> P
  U --> E["EMA 策略快照"]
  E --> F["难例探针"]
  F --> S
```

## 工程实践

复现先固定 `v1.4.1` 或上述提交，按 README 建环境、获取 G1 的 LAFAN1 重定向与资产，运行 `tools/test_env.py` 检查运动学和状态恢复。旧版 v1.2 的参数和权重规格不要直接套进 v1.3/1.4；研究历史结果应切回对应标签。对比 GPU 吞吐时固定仿真频率、并行环境、显存、编译缓存以及是否独占 GPU。

## 源码运行时序图

对齐 [`Huy-Quang-Dao/instantTrack`](https://github.com/Huy-Quang-Dao/instantTrack)（`cf3dfd24`）：

```mermaid
sequenceDiagram
  participant S as scripts/train.sh
  participant T as instanttrack.train
  participant C as MuJoCo Warp 采集流
  participant M as 世界模型与 critic 侧流
  participant E as tools/eval_batch.py
  S->>T: 载入 instanttrack 预设并启动
  loop 训练迭代
    T->>C: 用策略快照采集转移
    T->>M: 拟合动力学并提交 critic 更新
    T->>T: 用模型快照想象并更新策略和 EMA
    C-->>T: 下一轮写入转移缓冲
    M-->>T: 同步后续迭代快照
  end
  T-->>S: 写训练日志和 EMA 检查点
  S->>E: 离线对每个检查点评估全部片段
```

### 实验结果怎么读

单卡 RTX 5090、40 段 LAFAN1；达标定义为**连续三个检查点**归一化回报 ≥0.82 且零失败，报告该序列第一点的训练时间，不是第三点确认时刻。细协议的每个检查点重复四次，任一次片段失败都不算零失败。

| 口径 | 配置 | 达标起点 |
|---|---|---|
| 三分钟粒度，共享仿真器和评估器 | 社区 SuperMimic + EMA 3 种子；v1.2 5 种子 | 0.55 h；0.12 h |
| 同一粗协议 | v1.3 和 v1.4 各 5 种子 | 均在首个检查点达到，约 ≤3 分钟，不解析更早时刻 |
| 每 100 次迭代，四次评估 | v1.3 对照 / v1.4 开发配置，15 对种子 | 3.09 / 2.74 分钟；后者范围 2.21–3.61 |
| 同一细协议 | v1.4 发布预设，3 种子 | 2.77 分钟 |

15 对比较的训练吞吐子集（种子 10–14）从 10.28 提升到 11.87 次/秒；达标时间差的配对检验 p=0.10，证据不足以确认提升。不要把 v1.4 的 2.74 分钟与作者后来更正的早期 v1.3 无退火三种子数字混为一谈；后者扩到十种子为 3.17 分钟。训练墙钟计入编译预热、图捕获和检查点写入，不计离线评测。

## 局限

- 训练和评估用同一组 40 段动作；评估从首帧无噪声执行，无额外推搡或域随机化。本页 v1.4 速度对照未报告独立动作集泛化或真机验证。后续独立[真机论文](./paper-instanttrack-real-robot.md)使用另一套 48 段数据及物理配置，不与此处速度对照合并。
- 对照是同机的 SuperMimic 社区 mjlab 移植，不是 [SuperMimic 官方实现](./paper-supermimic.md) 或 H100 论文结果。达到三点阈值也不代表之后每个检查点都零失败。
- 训练的参考接触标注与评估的固定阈值可不同。作者观察到脚滑、根漂移与接触一致度不总是一起改善，建议分开记账。
- 发布仓库有训练和 ONNX 导出/播放脚本，但当前 GitHub Release 没有预训练权重附件。动作及其衍生物不适用代码 MIT。此次仅核对文档、源码入口和公开日志，没有复跑 GPU 或上机。

## 关联页面

- [全身控制](../concepts/whole-body-control.md)：分清跟踪策略的参考输入、低层动作与上层任务接口。
- [BlinkMimic](./blinkmimic.md)：从 v1.2 派生，部分改动又回流到 InstantTrack v1.3；不同 GPU 结果不能直接横比。
- [InstantAMP](./instantamp.md)：同类可微世界模型，但任务是速度跟踪与起身，不是给定轨迹跟踪。

## 参考来源

- [官方仓库、评估记录与版本归档](../../sources/repos/instanttrack.md)
- [官方项目展示与源码归档](../../sources/sites/instanttrack.md)

## 推荐继续阅读

先看 [SuperMimic](./paper-supermimic.md) 理解想象梯度，再用 [BFM 纵深路线](../../roadmap/depth-bfm.md) Stage 2 区分同集训练速度和未见动作覆盖。
