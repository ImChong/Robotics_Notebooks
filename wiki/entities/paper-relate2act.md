---
type: entity
project_id: relate2act
arxiv: "2612.02433"
project: https://relate2act.github.io/
tags: [paper, robotics, manipulation, imitation-learning]
status: complete
updated: 2026-12-03
summary: "显式预测当前指令和源／目标物体，以两者的几何历史驱动扩散动作解码，支持长程操作与熟悉元素的新组合。"
original:
  - ../../sources/papers/relate2act_arxiv_2612_02433.md
sources:
  - ../../sources/papers/relate2act_arxiv_2612_02433.md
  - ../../sources/sites/relate2act.md
  - ../../sources/repos/robocasa_relations.md
related:
  - ../methods/diffusion-policy.md
  - ../methods/imitation-learning.md
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/manipulation.md
---

# Relate2Act：面向长程操作的关系条件策略 / Relate2Act: A Relationship-Conditioned Policy for Long-Horizon Manipulation

## 一句话定义

把「当前该做哪条指令、该移动什么、以什么为参照」显式写入策略状态，再用所选两件物体的几何和目标关系生成动作。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| DDPM | Denoising Diffusion Probabilistic Model | 动作块迭代去噪 |
| FiLM | Feature-wise Linear Modulation | 按关系与几何调整 U-Net 特征 |
| ACT | Action Chunking with Transformers | 对照策略及可替换动作头 |
| 3DDA | 3D Diffuser Actor | 扩散策略对照 |

## 为什么重要

长程[机器人操作](../tasks/manipulation.md)中，同一个碗可能先是被移动的物体，下一步却变成放入橙子时的容器。仅识别物体或检查一次目标关系，不能保证按顺序完成整项任务。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 马里兰大学帕克分校（University of Maryland, College Park） |
| 论文 | [arXiv:2612.02433v1](https://arxiv.org/abs/2612.02433v1)，2026-12-01 提交 |
| 资源 | [作者项目页](https://relate2act.github.io/) · [RoboCasa-Relations 基准代码](https://github.com/relate2act/robocasa_relations) · [基准数据](https://huggingface.co/datasets/daniekpo/Robocasa-Relations) |

## 核心原理与流程

1. 将任务写成有序的「源描述、目标关系、参照物描述」三元组。Transformer 联合编码分组点轨迹、机器人状态历史及命令列表。谓词头先估计各关系是否成立，命令头再用历史和顺序选择当前步骤；后续操作可能改变先前已达成的关系，不能只用瞬时谓词判定进度。
2. 依据当前命令用两个物体指针选出源物体和参照物。解码器以两者质心与轴对齐尺寸历史、机器人状态及关系 one-hot 为条件，而不是读取整个场景的隐向量。
3. 先监督训练关系编码器：仿真用元数据，真机用示范轨迹运动与放置恢复标签。冻结编码器后用其预测训练[扩散策略](../methods/diffusion-policy.md)动作头。执行以最近 5 帧为条件，20 次去噪生成 16 步，只执行前 8 步，再重算关系。

```mermaid
flowchart LR
    H["对象点轨迹与机器人状态历史"] --> E["关系编码器"]
    C["有序命令：物体、关系、参照物"] --> E
    E --> P["估计各命令的关系状态"]
    P --> K["选择当前命令和源／目标物体"]
    K --> G["两物体质心与尺寸历史、目标关系、机器人状态"]
    G --> D["扩散解码得到 16 步动作块"]
    D --> X["执行前 8 步"]
    X --> H
```

## 源码运行时序图

仅对应已开源的 RoboCasa-Relations [评测入口](../../sources/repos/robocasa_relations.md)；项目页的论文策略代码仍标为待发布。示例用 ReplayPolicy 自查评测器，不是 Relate2Act 策略。

```mermaid
sequenceDiagram
    participant CLI as trial_evaluation.main
    participant Store as 试验清单与轨迹
    participant Env as RoboCasa 仿真环境
    participant Policy as ReplayPolicy 或外部策略
    CLI->>Store: 读取试验划分和初始场景
    CLI->>Env: 恢复试验环境
    CLI->>Policy: reset（试验与种子）
    loop 直到完成或耗尽预算
        CLI->>Policy: act（当前观测）
        Policy-->>CLI: 返回下一动作
        CLI->>Env: step 并判定放置关系
        Env-->>CLI: 下一观测与结果
    end
    CLI->>Store: 写入逐试验结果与汇总
```

## 工程实践与评测

| 设置 | Relate2Act | 对照 | 口径 |
|---|---:|---:|---|
| RoboCasa-Relations 已训练任务，追踪点 | 78.9% | 46.0% | 3DDA；整任务成功率 |
| 熟悉物体与关系的新组合，仿真点 | 47.4% | 12.1% | 3DDA；追踪点下 Relate2Act 为 37.7% |
| UR5e，全部任务 | 81/100 | 70/100 | 10 项任务；真机 3DDA 用同一相机的原生 RGB-D 前端 |
| UR5e，三子任务 | 63.3% | 23.3% | 3DDA 对照；两子任务两者均为 83.3% |

RoboCasa-Relations 包含 55 个基础任务、六种关系、每项 1–4 个子任务。评测区分新摆放、保留指令换序和熟悉元素的新三元组。50k 动作解码器更新达到 74.0%，对照 MT-ACT 在 300k 更新为 59.1%；前者不含单独预训练关系编码器的成本。

## 与其他方法对比

相较于较隐式的对象表示，Relate2Act 的关系编码器能单独检查选错步骤还是选错对象。仅在原 ACT 动作头前添加关系条件，仿真点的已训练任务成功率由 10.7% 升至 66.0%；换成扩散动作头则为 88.2%，不能把全部收益归因于动作头。和其他[具身智能体评测](../methods/embodied-agent-benchmarking.md)一样，需把感知输入条件与策略区别开。

## 局限与风险

- 仿真追踪点设置用仿真几何完成初始实例关联，不是纯视觉端到端。熟悉物体和关系的新组合不等于未见物体类别。
- 命令识别在保留演示帧是 99.5%，追踪点执行在换序划分降至 65.2%；源物体识别降至 56.9%。漏检、轨迹漂移和过早换步仍会放大错误。
- 尚未独立复跑仿真或真机；公开评测工具不替代论文策略和权重。

## 结论

显式跟踪执行进度和物体角色的收益主要出现在序列变长或组合变化时，单步不一定占优。

- 分别记录整任务成功率与条件子任务完成率，区分进度和动作问题。
- 日志保留当前命令、两物体 ID 和首次错误位置，排查过早或滞后换步。
- 分开报告追踪点与仿真点结果，并标注是否借助仿真几何初始化。
- 先用开源评测器重放校验协议；不要把重放成功当作策略复现。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) · [扩散策略](../methods/diffusion-policy.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md) · [机器人操作](../tasks/manipulation.md)

## 参考来源

- [论文全文归档](../../sources/papers/relate2act_arxiv_2612_02433.md)
- [作者项目与数据入口](../../sources/sites/relate2act.md) · [基准源码核对](../../sources/repos/robocasa_relations.md)

## 推荐继续阅读

- [原文方法、评测与附录](https://arxiv.org/html/2612.02433v1)
