---
type: entity
project_id: supermimic-amp-jonnyding
project: https://github.com/JonnyDing/supermimic_AMP/tree/supermimic
code: https://github.com/JonnyDing/supermimic_AMP/tree/supermimic
status: complete
updated: 2026-12-09
tags: [repo, humanoid, locomotion, amp, supermimic, model-based-rl, unitree-g1]
summary: "基于 mjlab 的 G1 速度跟踪与跌倒恢复实现：共享可微想象训练入口，AMP 只用于对应任务，公开 AMP 平地 ONNX 和真机接口。"
original:
  - ../../sources/repos/supermimic-amp-jonnyding.md
sources:
  - ../../sources/repos/supermimic-amp-jonnyding.md
related:
  - ../methods/amp-reward.md
  - ../methods/whole-body-motion-tracking.md
  - ./paper-supermimic.md
  - ./instantamp.md
---

# SuperMimic AMP：G1 从零训练、速度跟踪与跌倒恢复 | SuperMimic AMP: G1 Scratch Training, Velocity Tracking and Fall Recovery

## 一句话定义

JonnyDing 的 `supermimic_AMP` 将 G1 平地、粗糙地形的普通速度任务和 AMP 任务放在同一套 mjlab 世界模型训练流程中，并提供 AMP 平地策略导出及部署代码。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AMP | Adversarial Motion Priors | 用动作示范训练判别器提供风格奖励 |
| WMRL | World-Model Reinforcement Learning | 以拟合的世界模型构建想象训练轨迹 |
| BPTT | Backpropagation Through Time | 沿多步想象轨迹反传到策略 |
| GAE | Generalized Advantage Estimation | 形成价值训练目标的时序估计 |
| DDS | Data Distribution Service | 原生 Unitree SDK2 使用的通信中间件 |

## 为什么重要

[AMP 奖励](../methods/amp-reward.md) 与策略更新算法是两层设计。这里把判别器产生的风格约束放进可微动力学训练流程，不用 PPO 的概率比裁剪；普通速度任务则不载入 AMP 专家动作。对 [全身运动跟踪](../methods/whole-body-motion-tracking.md) 来说，该仓更适合对照控制接口、运动风格和稳定性，不是按给定时间轴跟踪整段参考动作的专用评测。

## 核心原理与流程

四个任务均把四帧观测按时间顺序拼接，输出 G1 的 29 维关节动作，默认 50 Hz。AMP Flat 的 384 维输入和解析任务头是特例；其他三个任务使用学习式观测、奖励与终止头，粗糙地形任务还要在想象中预测地形扫描。物理采样来自 mjlab 仿真，不是实机在线训练。

```mermaid
flowchart LR
    E["mjlab 任务采样"] --> R["连续回放"]
    R --> M["拟合可微动力学"]
    R --> F["仅 AMP 任务更新风格判别器"]
    R --> B["采样想象起点"]
    M --> H["展开想象轨迹"]
    F --> H
    B --> H
    H --> A["BPTT 更新策略"]
    H --> V["GAE 拟合价值网络"]
    A --> E
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant T as scripts/train.py
    participant L as train_fast.py
    participant E as OnlineCollection 与 mjlab
    participant R as SequenceReplay
    participant P as WorldModel 与想象更新
    T->>L: CLI 配置任务与 WMRL 默认项
    loop 每轮训练
        L->>E: 用当前策略推进仿真
        E->>R: 保存模拟转移
        L->>R: 抽取连续窗口和想象起点
        L->>P: 拟合动力学并按需更新 AMP 判别器
        L->>P: 冻结世界模型与 critic 参数后展开
        P-->>L: actor 梯度与拟合 critic 所需回报
    end
    L-->>T: 保存检查点和训练状态
```

源自固定版本的 `scripts/train.py`、`supermimic/cli.py`、`supermimic/train_fast.py` 及 `core/collection.py`。保存的学习状态不含回放；续训启动新的仿真回合重新采集。

## 工程实践

| 范围 | 官方实现边界 |
|---|---|
| 训练与播放 | Flat/Rough 均有 AMP 与普通速度版本；四任务可播放匹配检查点。四帧观察顺序依赖随仓 mjlab 补丁，不能用删掉 history 配置来匹配旧模型。 |
| 固定评测及导出 | AMP Flat 专用。ONNX 内嵌归一化，当前导出与 sim2sim 使用 384 维输入约定，不能直接替换为粗糙地形策略。 |
| 实机链路 | Python ONNX 推理，C++ DDS 传输；源码和动图不等于安全验证，也不能据此推断跌倒后的状态。 |

## 评测证据与局限

- **功能覆盖：** 作者报告四任务的小规模训练与重新加载，另有三个新增任务续训检查；未建立这些新增任务的长时间收敛结论。
- **单次仿真：** 随附 66,000 步 AMP Flat 的原生 MuJoCo CPU 回放从标称姿势开始，指令为前进 0.5 m/s、无随机化、60 s；记录的平面速度 RMSE 约 0.188 m/s。不能与训练用的 AMP 回报、未知环境跌倒恢复率或真机可靠性混用。
- **横向对照：** [InstantAMP](instantamp.md) 是另一个 JAX/MuJoCo Warp 实现；二者的模型后端、任务和训练计时口径不同。不能把该项目的发布资产或演示归给 InstantAMP，亦不能把它们当作四足 LuBan 的代码。
- **验证范围：** 本次仅静态核对源码和报告，不执行 GPU 训练、仿真回放或真机。根仓的完整许可范围未确认。

## 结论

这套代码适合把 AMP 判别器、世界模型策略更新、仿真回放和真机接口分开审查。复现应先固定任务、帧历史顺序与检查点，再分别验证速度跟踪、跌倒恢复和部署安全。

## 参考来源

- [上游代码与报告归档](../../sources/repos/supermimic-amp-jonnyding.md)

## 关联页面

- [AMP 风格奖励](../methods/amp-reward.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [SuperMimic 论文](paper-supermimic.md)
- [InstantAMP](instantamp.md)

## 推荐继续阅读

- [作者中文说明和验证边界](https://github.com/JonnyDing/supermimic_AMP/blob/596dfe37e0f75769b635386cd589960cce7faaa2/README_zh.md)
