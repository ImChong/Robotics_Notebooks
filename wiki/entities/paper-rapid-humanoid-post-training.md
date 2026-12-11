---
type: entity
project_id: rapid-humanoid-post-training
tags: [paper, humanoid, loco-manipulation, distillation, reinforcement-learning, human-in-the-loop]
status: complete
updated: 2026-12-10
arxiv: "2611.41658"
project: "https://song-kun.github.io/RAPID/"
summary: "RAPID 通过离线行为克隆、学生访问状态上的教师蒸馏及人工纠正引导的块级 IQL，把黑箱教师变成可独立部署的任务专用人形策略。"
original: ../../sources/papers/rapid_humanoid_arxiv_2611_41658.md
sources:
  - ../../sources/papers/rapid_humanoid_arxiv_2611_41658.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/robot-policy-learning.md
  - ../methods/action-chunking.md
  - ./paper-gr00t-n1-7.md
  - ./paper-resop-sharing-corrections.md
---

# RAPID：与教师架构无关的真机人形操作后训练 | RAPID: Architecture-Agnostic Post-Training for Real-World Humanoid Manipulation

## 一句话定义

给定可查询动作但无须访问参数的教师，RAPID 先训练小型学生，再让它在自己遇到的状态下学纠错，最后用人工接管数据和奖励精炼为可独立执行的全身操作策略。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BC | Behavior Cloning | 模仿教师的观测—动作轨迹 |
| OPD | On-Policy Distillation | 用学生到达的状态重新查询教师 |
| IPR | Intervention-guided Policy Refinement | 用纠正数据及奖励精炼学生 |
| IQL | Implicit Q-Learning | 从记录的动作块学习价值，避免显式最大化未见动作 |
| ACT | Action Chunking with Transformers | 学生的动作块预测骨干 |

## 为什么重要

高容量的通用策略并不总能低延迟运行，也未必能直接微调。RAPID 将教师的角色限定为提供训练期间的动作，再单独部署 DINOv3 视觉编码器与 ACT 学生。这里的「与架构无关」不表示不需要接口：教师动作仍须映射到同一全身命令语义。

## 核心机制与流程

```mermaid
flowchart TD
    T["冻结教师：仅查询动作"] --> O["离线教师轨迹 → 学生行为克隆"]
    O --> S["学生执行与访问新状态"]
    S --> H["训练中人触发教师接管，录到后续阶段"]
    H --> M["记录完成后查询教师：干净图像及相同遮挡"]
    O --> M
    M --> S
    M --> I["IPR：学生执行 + 人工全身纠正"]
    I --> R["用实际执行动作，写奖励及接管标记"]
    R --> Q["块级 IQL 更新学生"]
    Q --> I
    Q --> D["部署仅运行学生"]
```

1. **离线模仿：** 用冻结教师的数据建立基本可执行的学生策略，保留固定离线缓冲。
2. **OPD：** 学生跑真机，偏离后由人工触发教师接管，将监督扩展到任务后段；采集后再对学生访问状态做教师标注。同一遮挡图像分别送入师生比动作，而不比隐藏特征。遮挡查询不在控制循环内。
3. **IPR：** 人工纠正真正执行的动作才进经验池。用任务奖励和接管惩罚做 IQL，按整个动作块估值和优势加权。交还控制后重新推理，连续命令以最后一条人工命令为参考，而非继续旧的动作块；减小跳变不是硬件安全保证。

## 工程实践

- 验收先拆三段：策略每块预测 16 步、实际执行前 10 步（30 Hz，约 333 ms 一次交接），全身控制器 50 Hz，底层关节 PD 1 kHz。命令更新间隔不是模型推理时延。
- 基准分别统计自主成功、训练人工接管次数和接管边界的命令差。在抓水果的两次训练对照中，OPD 组平均从无 OPD 的 52.5 次降到 20 次，不将 61.9% 推广到四项任务。
- 作者项目页未给出可运行源码、权重或数据；流程图依据论文算法 1，不是已验证的源码时序。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

真机在 LimX Oli 上完成，双 BrainCo Revo 1 手、头部 RGB，后两项加腕部相机；四项实验使用 GR00T N1.7 教师。

| 任务 | 基线 → RAPID | 后训练时长 |
|---|---|---|
| 抓水果 | 10/27 → 24/27 | 1.003 小时 |
| 挂杯 | 3/20 → 16/20 | 0.95 小时 |
| 清理垃圾 | 4/20 → 18/20 | 0.94 小时 |
| 收衣物 | 2/20 → 20/20 | 0.73 小时 |

**20.51% → 89.72% 是四项等权平均**，不是把所有回合合并统计。后训练计交互、复位、教师查询、人工纠正和更新，不计 GR00T 预先微调或独立评测。同一抓水果输入下，每个动作块前向计算约 **771.75 → 10.20 GFLOPs**（减少 98.68%）；这不是实测端到端延迟。

## 与其他工作对比

相比保留大模型特征抽取的 [RL Token](paper-rcl-2604-23073-rl-token-bootstrapping-online-rl-with-vision-lan.md) 对照实现，RAPID 学生部署时不依赖教师。GPT-6.1 Sol 和 Fast-WAM 迁移测试只在仿真 Push-T，10 个初始配置各重复 4 次，报告最大覆盖率而非完整任务成功。仿真 GPT 教师到学生的约 509 倍是整条 rollout 时间之比，包含远程调用和任务推进差异，不能写作真机速度提升。

## 结论

把通用教师用于训练期标注、把实际执行交给更小的学生，是降低部署计算的关键。比较时应分别报告教师预训练成本、现场后训练时长、自治成功率与命令闭环指标。

## 局限与风险

「黑箱」仍依赖训练期可查询教师，并不免除任务级真实交互、反馈和人工操作。四项真机样本小，跨教师架构验证来自仿真。平滑交还只展示少量命令轨迹，不等于量化通过实机接触或安全测试。

## 关联页面

- [人形移动操作](../tasks/loco-manipulation.md) · [机器人策略学习](../methods/robot-policy-learning.md)
- [动作分块](../methods/action-chunking.md) · [GR00T N1.7](paper-gr00t-n1-7.md)

## 参考来源

- [固定版本全文归档及阅读索引](../../sources/papers/rapid_humanoid_arxiv_2611_41658.md)

## 推荐继续阅读

- [ReSOP：共享动作修正器](paper-resop-sharing-corrections.md) · [RAPID 官方项目演示](https://song-kun.github.io/RAPID/)
