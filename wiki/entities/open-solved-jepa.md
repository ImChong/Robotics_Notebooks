---
type: entity
project_id: open-solved-jepa
project: https://github.com/vanwayplus/open_solved_jepa
code: https://github.com/vanwayplus/open_solved_jepa
repository_owner: vanwayplus
tags: [repo, manipulation]
status: complete
updated: 2026-12-16
original:
  - ../../sources/repos/open-solved-jepa.md
sources:
  - ../../sources/repos/open-solved-jepa.md
related:
  - ../concepts/world-action-models.md
  - ../tasks/manipulation.md
summary: "用 INTACT 思路做作者自己的小模型实现；对时间差分的对齐和静态端点对齐分别做对照。仓库另含视觉目标变体，带参考目标帧的实验不可当作纯语言政策结果。"
---

# JEPA 操作策略的非官方复现 | open_solved_jepa: Unofficial JEPA Manipulation Reproduction

## 一句话定义

用 INTACT 思路做作者自己的小模型实现；对时间差分的对齐和静态端点对齐分别做对照。

## 英文缩写速查

- **JEPA**（Joint Embedding Predictive Architecture）：联合嵌入预测架构。

## 为什么重要

可用公开基准区分作者自己的可复现实验与其对外部演示的推测。

## 核心机制

用 INTACT 思路做作者自己的小模型实现；对时间差分的对齐和静态端点对齐分别做对照。仓库另含视觉目标变体，带参考目标帧的实验不可当作纯语言政策结果。

```mermaid
flowchart LR
    A["LIBERO 示范"] --> B
    B["对齐视觉、文本与关节状态的变化"] --> C
    C["预测动作块"] --> D
    D["MuJoCo 闭环验证"]
```

## 实验与评测

作者 README 的四套 LIBERO 宏平均：V0 10-shot 57.5%，20-shot 51.7%，静态基线 17.5%；LIBERO-10 分别 20.0% 和 16.7%。仅能说明该训练预算、检查点和评测下的结果，不能声称少数据更优。

## 与其他工作对比

该仓明确不是原作者发布，也不是 INTACT-JEPA 原项目。1.83 ms 是特定 H200 配置的模型调用测量，不是传感到执行频率；与大型预训练 VLA 的公开数值不是同数据同预算公平对照。

## 源码运行时序

静态核对 src/eval_mujoco.py、src/models.py；本次未运行。

```mermaid
sequenceDiagram
    participant E as 评测入口
    participant P as 策略与仿真
    E->>P: 按任务复位 LIBERO 仿真
    P-->>E: 相机、归一化状态与历史动作送入 act_direct
    E->>P: 执行动作块中的当前步
    P-->>E: env.step 返回观测并检查成功
```

## 工程实践

按评测配置分别登记纯语言和带未来参考的分支，并报告任务分项，不以宏平均掩盖 LIBERO-10。

## 局限

不同示范数的同训练步数会改变遍历次数；作者记录的归一化异常只是该检查点诊断。

## 推荐继续阅读

复查仓库 README、benchmarks/README.md、评测循环和许可证。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [模仿学习：核对示范和执行条件](../methods/imitation-learning.md)

- [方法入口](../concepts/world-action-models.md)
- [应用与验证](../tasks/manipulation.md)

## 参考来源

- [一手原文](https://github.com/vanwayplus/open_solved_jepa) · [源码快照](https://github.com/vanwayplus/open_solved_jepa/tree/fe5a80305fbfded21a6a9d4c81e4aad59253b38d)（MIT，查 src/eval_mujoco.py、src/models.py）
- [核查归档](../../sources/repos/open-solved-jepa.md)
