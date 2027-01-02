---
type: entity
tags: ["paper", "humanoid", "whole-body-control", "keypoint", "hmi-papers"]
status: complete
updated: 2027-01-02
arxiv: "2606.29209"
code: https://github.com/hazel-hammer/Anybody
venue: "arXiv · 2026"
summary: "AnyBody（HMI P039）：把物理技能压入潜在解码器，再用关键点条件补全器从任意稀疏关键点子集推断可行全身意图并执行。"
related:
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../tasks/humanoid-locomotion.md
  - ./paper-bfm-17-maskedmimic.md
  - ../methods/beyondmimic.md
  - ../concepts/whole-body-control.md
  - ./paper-gmt.md
  - ../entities/humanoid-motion-intelligence.md
original:
  - ../../sources/papers/anybody-2606-29209v1.md
sources:
  - ../../sources/papers/anybody-2606-29209v1.md
  - ../../sources/papers/hmi_p039_anybody-keypoint-humanoid-control.md
  - ../../sources/repos/humanoid-motion-intelligence.md
authors:
  - "Shuning Li"
  - "Sikai Li"
  - "Jiachen Li"
  - "Mingyu Ding"
institutions: [georgia-tech]
---

# 任意关键点引导的人形全身控制 / AnyBody: Free-Form Whole-Body Humanoid Control from Arbitrary Keypoint Guidance

> 署名核对（2027-01-02）：[arXiv:2606.29209v1 作者元数据](https://arxiv.org/abs/2606.29209v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2606.29209v1) 中明确匹配的已注册机构：Georgia Institute of Technology。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

AnyBody 把稀疏关键点指令映射到共享运动潜空间，再用冻结的关节解码器补全未指定身体部位的协调动作。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
| --- | --- | --- |
| KP5 | Five Keypoints | 躯干、双腕、双踝五个可见输入槽位 |
| POI | Point of Interest | 当前要追踪或验收的位置 |
| PPO | Proximal Policy Optimization | 教师学习与潜空间任务微调 |
| VR | Virtual Reality | 用头显采集真实遥操作引导 |

## 为什么重要

只指定手腕时，其他肢体仍需维持平衡并协调运动。用固定全身动作输入会把控制接口绑定到采集装备；此方法让同一个控制器处理论文定义的不同关键点子集。

## 核心原理

1. 以约 140 小时筛选并通过 IK 重定向到 29 自由度 G1 的 Bones-Seed 动作训练全状态教师；用户侧无显式逐帧 IK 并不等于训练无需重定向。
2. 将教师蒸馏到关节条件的潜空间和解码器。冻结该解码器后，用掩码课程训练关键点 Transformer，使其潜变量及解码动作和关节条件路径一致。教师跟踪和奖励涉及 14 个预定义关键点，但部署编码器的「任意子集」在 KP5 的槽位中选取。
3. 对避障伸手或空中书写，可在潜空间中继续用 PPO 适配，仍保留运动解码器。

```mermaid
flowchart LR
    T["全状态教师"] --> Z["潜空间与关节解码器"]
    C["稀疏关键点与可见性掩码"] --> K["关键点 Transformer"]
    K --> Z
    Z --> J["全身关节目标"]
    R["可选任务强化学习"] --> K
```

## 工程实践

过滤后的公开动作语料、重定向和 `.npz` 转换是三个不同环节。官方训练脚本的旧日志检查点路径需要替换为实际工件；不能将脚本中的路径当作已随仓发布的可用权重。

### 源码运行时序图

[固定官方快照](https://github.com/hazel-hammer/Anybody/tree/0cffa139eab0bc145c9216223e249f03c67a324c) 的 Isaac Lab 训练链，非 VR 真机部署时序。

```mermaid
sequenceDiagram
    participant S as 分阶段训练脚本
    participant T as scripts/rsl_rl/train.py
    participant E as Isaac Lab 任务
    participant R as MotionOnPolicyRunner
    S->>T: Stage 2 设置任务、动作数据与关节教师检查点
    T->>E: gym.make 构造关键点蒸馏环境
    T->>R: 构造并启动训练，输出 Stage 2 检查点
    S->>T: Stage 3 设置障碍任务与 encoder-decoder warmstart
    T->>R: 以对应配置做潜空间强化学习
```

## 实验评测与对比

- 表 1 仿真：五点成功率 **97.6%**、单腕 **93.7%**、仅躯干 **94.3%**；这些输入条件的 POI 位置误差不是对同一组全身点求出的，因此不能据此断言单躯干比五点更准确。
- 表 2 仿真：容器避障组经 PPO 后 **3.04% → 95.56%**，空中书写 **0% → 97.87%**。前者末端终点阈值 2 cm，后者沿全轨迹阈值 5 cm，二者不是同一种成功定义。
- 真机 §4.3 与附录 D 用 Unitree G1 和 Apple Vision Pro 展示单腕/双腕遥操作；不要把表 1、2 的成功率归到真机展示。

## 局限与风险

非常见或分布外动作仍可能跟踪失败，论文未含灵巧手控制，不是任意目标、传感组合或高动态动作的实机可行性保证。

## 结论

关键价值是同一个解码器接纳多个稀疏输入配置；评测与复现时要分清指定点误差、全身稳定性和任务适配结果。

## 关联页面

- [人形行走](../tasks/humanoid-locomotion.md) · [强化学习](../methods/reinforcement-learning.md) · [模仿学习](../methods/imitation-learning.md)
- [全身控制](../concepts/whole-body-control.md)

## 参考来源

- [原文、代码与实验口径归档](../../sources/papers/anybody-2606-29209v1.md)
- [HMI P039 策展笔记](../../sources/papers/hmi_p039_anybody-keypoint-humanoid-control.md)

## 推荐继续阅读

对照表 1 和附录 A.1 核对命令点集合，再看表 2 和 §4.3 的任务与硬件边界。
