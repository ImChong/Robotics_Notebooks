---
type: entity
project_id: instanttrack-real-robot
arxiv: "2612.09601"
project: https://huy-quang-dao.github.io/instantTrack/real/
code: https://github.com/Huy-Quang-Dao/instantTrack/tree/instanttrack-blinkreactor
code_scope: instanttrack-blinkreactor
project_distinction: "arXiv:2612.09601 是独立真机论文；原 InstantTrack 项目页记录训练器及旧版吞吐实验。"
tags: [paper, humanoid, motion-tracking, unitree-g1, sim-to-real, motion-retargeting]
status: complete
updated: 2026-12-12
summary: "物理重定向和仿真训练两次对齐 G1；单张 RTX 5090 训练 15 分钟，实机展示七段动作，仿真延迟对照与实机演示分开。"
original:
  - ../../sources/papers/instanttrack-real-robot.md
sources:
  - ../../sources/papers/instanttrack-real-robot.md
  - ../../sources/sites/instanttrack-real.md
  - ../../sources/repos/instanttrack-real.md
related:
  - ./instanttrack.md
  - ./blinkreactor.md
  - ../methods/reactor-physics-aware-motion-retargeting.md
  - ../tasks/humanoid-locomotion.md
---

# 物理感知重定向与真机分钟级动作跟踪 | Physics-Aware Retargeting and Minute-Scale Motion Tracking on a Real Robot

## 一句话定义

训练前先让参考动作符合目标机器人的摩擦和自碰撞，再让跟踪器在带相同物理约束、但参数随机化的模拟机器人上训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IMU | Inertial Measurement Unit | 提供机身姿态和角速度 |
| ONNX | Open Neural Network Exchange | 导出策略、参考动作和元数据的模型格式 |
| PD | Proportional–Derivative | 低层比例–微分跟踪控制 |
| DDS | Data Distribution Service | 仿真和真机向控制器提供机器人消息的接口 |

## 为什么重要

Huy Quang Dao、Le Chuong Nguyen 的独立研究把「训练得快」和「上机能执行」分开。物理上不可达的参考动作不会因为训练加速而变得合理；同样，合理参考也不能替代贴近真机的训练模型。

## 核心原理

[blinkReactor](./blinkreactor.md) 在目标 G1 模型中重定向人体动作：加入电机摩擦、自碰撞代理，保留小幅残余根部外力。随后用同样的物理建模和包含命令延迟、质量等因素的域随机化训练；[InstantTrack](./instanttrack.md) 在 4,096 个 MuJoCo Warp 环境中采样，策略通过可微世界模型上的想象轨迹更新，而非对物理仿真器直接求导。

```mermaid
flowchart LR
  A["人体动作"] --> B["在目标机器人模型上重定向"]
  B --> C["参考关节轨迹"]
  C --> D["带对应物理约束与随机化的跟踪训练"]
  D --> E["导出 ONNX"]
  E --> F["独立仿真模型施加扰动"]
  F --> G["G1 真机定性片段"]
```

## 评测与证据

| 证据 | 作者结果 | 如何解读 |
|---|---|---|
| 参考动作自穿透超过 2 mm | 理想化模型 26.9%，目标机器人模型 0.5% | 两套物理重定向各用 48 段；按模拟碰撞代理测量 |
| 训练集回放 | 9 分钟后 48 段零失败；15 分钟停训 | 单张 RTX 5090，同集无随机化，不是未知动作泛化 |
| sim-to-sim 存活，全部条件 | 240/252 对 229/252；剔除两段后的五片段子集 178/180 对 165/180 | 条件与片段配对；20 ms 延迟是 28/28 对 23/28。跳跃单项反而是 26/36 对 32/36 |
| 29 自由度 G1 真机 | 七个小范围 LAFAN1 片段；机载推理平均 3.9 ms，200 步最大 8.3 ms | 质性演示，不是 7/7 成功率；推理耗时不含传感器、DDS 和电机管线 |

## 工程实践

开源分支有训练、部署、导出和评估日志；此次仅静态核对，未运行训练或动真机。作者以 500 个随机状态对比 C++ 与 Python 观测，最大差 4.8×10⁻⁷。值得先对齐观测、动作尺度、硬件版本与位置目标语义，再对比带扰动的独立仿真。实机视频用的静立交接控制器未发布，公开 Velocity 路径不可直接视为等价。

### 源码运行时序图

对应 [固定提交的 C++ 跟踪状态](https://github.com/Huy-Quang-Dao/instantTrack/blob/fcc9bd8bd97f9689a081d246e8ab1f427a2a2fe1/deploy/unitree_rl_lab/deploy/robots/g1_29dof/src/State_InstantTrack.cpp)：

```mermaid
sequenceDiagram
  participant F as G1 状态机
  participant R as 编码器与 IMU 状态
  participant T as 跟踪线程 50 Hz
  participant O as ONNX Runtime
  F->>T: 进入跟踪状态，启动线程
  T->>O: 查询起始参考姿态
  T->>R: 对齐起始航向
  loop 每次策略更新
    T->>R: 读取状态并检查机身倾斜
    T->>O: 传入观测历史和参考帧索引
    O-->>T: 返回动作和下一帧参考姿态
    T->>T: 检查有限值并更新目标缓存
  end
  loop 低层 1 kHz
    F->>T: 读取最近的位置目标和 PD 增益
    F->>R: 写出低层命令
  end
  T-->>F: 故障切 Passive，片段结束交还配置状态
```

## 与其他工作对比

旧版 InstantTrack 的 2.74 分钟指 40 段同集仿真的达标起点，不是这篇论文的真机部署结果。LoNG 则从导航目标和头部深度观测直接控制步态与视线，并不跟踪人体参考轨迹。

## 结论

此研究验证的是目标机器人模型上的参考动作和训练模型同时贴近硬件，而不是单靠增大训练吞吐就能部署。

- 比较重定向质量时同时检查自穿透、动作幅度及各动作的失败数。
- 把同集训练回放、独立模型扰动测试、真机片段三个分母分开记录。
- 上机复现不能只看 ONNX 推理速度；站立交接和低层命令节拍也必须验证。

## 局限与风险

主要训练设置各一个种子；早期 34 段逐步加物理项的试验和最终 48 段对照不是一张可混合的消融表。七个实机片段空间有限，视频未提供整套成功率；固定快照未见现成 ONNX 权重，实机同款静立控制器亦未发布。

## 关联页面

- [InstantTrack 训练器](./instanttrack.md)
- [ReActor 物理感知动作重定向](../methods/reactor-physics-aware-motion-retargeting.md)
- [人形机器人行走与运动控制](../tasks/humanoid-locomotion.md)

## 参考来源

- [论文 v1 全文归档](../../sources/papers/instanttrack-real-robot.md)
- [官方真机演示页归档](../../sources/sites/instanttrack-real.md)
- [真机分支、评估和公开范围](../../sources/repos/instanttrack-real.md)

## 推荐继续阅读

- [作者项目页的七段真实机器人演示](https://huy-quang-dao.github.io/instantTrack/real/)
