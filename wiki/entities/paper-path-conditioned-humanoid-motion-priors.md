---
type: entity
project_id: path-conditioned-humanoid-motion-priors
arxiv: "2612.24638"
tags: [paper, humanoid, control]
status: complete
updated: 2026-12-17
original:
  - ../../sources/papers/path-conditioned-humanoid-motion-priors.md
sources:
  - ../../sources/papers/path-conditioned-humanoid-motion-priors.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ./paper-supermimic.md
summary: "动捕全身参考到路径与本体反馈到关节目标。"
---

# 用人类步态先验做路径条件的人形全身控制 | Learning Motion Priors for Robust Human-Like Path-Conditioned Humanoid Whole-Body Control

## 一句话定义

从人类全身跟踪器把步态先验迁移到局部路径条件策略。

## 英文缩写速查

- **DoF**：自由度。
- **P95**：95% 的样本不超过该时延。

## 为什么重要

这个案例把「动捕全身参考」和「路径与本体反馈到关节目标」放在同条链路上；两端的数据与验收口径需要分开。

## 核心机制

从人类全身跟踪器把步态先验迁移到局部路径条件策略。先用约 47 小时动捕训练教师，冻结编码和解码模块并蒸馏路径 encoder；随后从学生实际访问的仿真状态出发，用 16 步世界模型推演与教师监督共同优化路径编码器和动作解码器。行进方向与机身朝向可分开指定。

```mermaid
flowchart LR
  N0["动捕全身参考"] --> N1
  N1["训练跟踪器"] --> N2
  N2["蒸馏局部路径编码"] --> N3
  N3["学生状态上的闭环优化"] --> N4
  N4["路径与本体反馈到关节目标"]
```

## 实验与评测

100 条仿真测试路径中，蒸馏版和闭环优化版均走完；闭环优化使平均平面速度误差从 0.229 降至 0.117 m/s、本体坐标关键点误差从 6.48 降至 2.69 cm。29 自由度 A3 真机用 60 个路径点覆盖 1.2 s，50 Hz 运行，RK3588 网络推理均值 2.286 ms、P95 2.353 ms。

## 源码运行时序图

不适用。本次未核实可运行的官方实现；上图来自原文公开说明，不表示代码调用关系。

## 工程实践

复验优先锁定输入来源、机器人本体与执行条件，再按上面列出的协议比较。同一案例的平均得分、任务通过率与真机证据不可互换。

## 局限与风险

真机运动为定性展示；网络延迟不是传感器到执行器总延迟。未核实独立项目页、官方代码或权重。

## 结论

从人类全身跟踪器把步态先验迁移到局部路径条件策略。

- 复查训练和上线分别保留哪些模块。
- 记录评测分母与适用条件。
- 清楚标注相应代码、权重和公开验证的边界。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [障碍地形](../tasks/stair-obstacle-perceptive-locomotion.md)
- [SuperMimic](./paper-supermimic.md)

## 参考来源

- [一手原文及核对记录](../../sources/papers/path-conditioned-humanoid-motion-priors.md)


## 推荐继续阅读

对照原文所列训练流程、对应的实验设置和限制；以官方材料而非本页数值替代验收。
