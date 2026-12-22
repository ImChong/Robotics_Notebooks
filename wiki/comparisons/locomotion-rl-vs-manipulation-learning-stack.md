---
type: comparison
tags: [robot-learning, reinforcement-learning, imitation-learning, vla, locomotion, manipulation, loco-manipulation, shenlan, taxonomy]
status: complete
updated: 2026-12-22
related:
  - ./rl-vs-il.md
  - ./robot-learning-five-paradigms-taxonomy.md
  - ../methods/reinforcement-learning.md
  - ../methods/imitation-learning.md
  - ../methods/diffusion-policy.md
  - ../methods/vla.md
  - ../methods/beyondmimic.md
  - ../methods/action-chunking.md
  - ../tasks/loco-manipulation.md
  - ../queries/embodied-fm-taxonomy-loop.md
  - ../overview/shenlan-embodied-ai-fundamentals-series.md
original:
  - ../../sources/papers/amp.md
  - ../../sources/papers/beyondmimic_reading_arxiv_2508_08241.md
  - ../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md
  - ../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
sources:
  - ../../sources/papers/amp.md
  - ../../sources/papers/beyondmimic_reading_arxiv_2508_08241.md
  - ../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md
  - ../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
  - ../../sources/blogs/wechat_shenlan_locomotion_rl_vs_manipulation_il_vla.md
summary: "运控（locomotion）与操作（manipulation）虽都输出关节控制，但知识缺口不同：前者常缺接触动力学中的身体经验、适合仿真 RL 大规模试错；后者常缺场景语义与任务步骤、更常从示范、Diffusion 与 VLA 预训练出发；全身系统正通过分层接口汇合。"
---

# 运控 RL vs 操作 IL/VLA：为什么「走路」和「干活」算法栈不同？

## 一句话定义

运控常用仿真试错学习平衡与抗扰，操作常用示范学习任务步骤。选型时先判断哪种反馈能以更低成本解释一次失败。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 从环境交互奖励优化策略；运控侧常配合仿真并行采样 |
| IL | Imitation Learning | 从专家示范学习；操作侧常用遥操作轨迹初始化 |
| AMP | Adversarial Motion Prior | 用判别器从参考动作学风格奖励，再与任务奖励联合 RL |
| ACT | Action Chunking Transformer | 一次预测连续动作块，缓解逐步误差累积 |
| VLA | Vision-Language-Action | 视觉、语言与动作统一的条件策略 |
| DP | Diffusion Policy | 学习动作分布的生成式模仿策略 |
| WBC | Whole-Body Control | 协调多关节满足平衡与跟踪的全身控制 |

## 为什么重要

- **破除误解**：AMP 与 ACT 最终都可输出关节目标；差别不在「高层 vs 底层」二分，而在 **学习信号从哪来、试错是否可承受**。
- **选型补维**：相对 [RL vs IL](./rl-vs-il.md) 的范式对照与 [五大学习范式](./robot-learning-five-paradigms-taxonomy.md) 的信号 taxonomy，本页按 **任务形态（loco / manip / loco-manip）** 解释当代工程栈为何分化。
- **合流导航**：UMI on Legs、BeyondMimic、RLT 等系统展示 **各段算法做自己最便宜的一段** 的分层趋势。

## 三个引导问题

| 问题 | 运控读法 | 操作读法 |
|------|----------|----------|
| 数据已告诉什么？ | 参考动作/姿态「应该像什么样」 | 示范轨迹「成功时怎么做」 |
| 还缺什么？ | 接触、平衡、扰动下的闭环实现 | 物体/指令语义；偏离后的修正 |
| 外部注入怎样最划算？ | 仿真 RL + 风格先验（AMP 等） | 示范 + 生成模型（DP）+ VL 预训练（VLA） |

## 流程总览：知识缺口 → 算法分工

```mermaid
flowchart TB
  subgraph loco["运控 Locomotion"]
    L1["目标常已明确<br/>速度/姿态/跟踪"]
    L2["缺：接触动力学经验"]
    L3["仿真 RL 大规模试错"]
    L4["AMP / 跟踪 RL<br/>参考动作作风格或目标"]
    L1 --> L2 --> L3 --> L4
  end
  subgraph manip["操作 Manipulation"]
    M1["需理解场景与指令"]
    M2["缺：语义 + 偏离修正"]
    M3["人类示范缩小搜索"]
    M4["DP / VLA / Flow 动作头"]
    M1 --> M2 --> M3 --> M4
  end
  subgraph fuse["全身合流 Loco-Manipulation"]
    F1["UMI on Legs<br/>示范末端 + RL 全身"]
    F2["BeyondMimic<br/>RL 技能 + Diffusion 组合"]
    F3["RLT<br/>VLA 理解 + 在线 RL 精修"]
  end
  loco --> fuse
  manip --> fuse
```

## 运控：为什么有人类动作还要 RL？

- **参考动作 ≠ 控制程序**：视频/动捕给出姿态序列，不直接给出力矩、接触恢复与机–人形态差下的可行解。
- **AMP 分工**：判别器学「什么样算自然」，RL 学「怎样才能做到」——数据与试错回答不同子问题。
- **BeyondMimic 分工**：参考 → 跟踪目标，仿真 RL 练习；高动态技能依赖失败率加权采样与适度域随机（详见 [BeyondMimic](../methods/beyondmimic.md)）。
- **试错经济学**：目标可评价、失败可在仿真重复 → RL 适合寻找难手工编写的全身协调。

## 操作：为什么常从示范与生成模型出发？

- **稀疏奖励信息不足**：「没插进去」难以告诉机器人是抓偏、朝向错还是接触力不对。
- **ALOHA + [ACT](../methods/action-chunking.md)**：遥操作记录成功路线，比从零探索更高效。
- **分布偏移**：测试状态偏离示范分布时误差累积；常见路径是 **示范初始化 + RL/在线校正**（见 [DAgger](../methods/dagger.md)）。
- **多解性**：[Diffusion Policy](../methods/diffusion-policy.md) 建模动作分布，避免对多条合理轨迹取平均产生穿障解。

## 概念层澄清（常被混用）

| 名称 | 解决什么 | 不是什么 |
|------|----------|----------|
| Diffusion | 如何从分布采样动作 | 不等于 VLA |
| Transformer | 组织序列/多模态的计算图 | ACT 用 Transformer 但不是 LLM |
| VLA | 图像+语言→任务相关行为 | 不自动替代低层跟踪/WBC |
| Flow Matching（π₀） | 连续动作生成模块 | 可与 VLM 表征分工组合 |

开放任务上，[VLA](../methods/vla.md) 借用互联网 VL 先验；固定窄任务上专用 DP 仍可能更优——OpenVLA 文内对比即此逻辑。

## 全身合流：三类接口范式

| 系统 | 便宜信号在上层 | 便宜信号在下层 | 连接接口 |
|------|----------------|----------------|----------|
| **UMI on Legs** | 真实示范 → 末端轨迹 | 仿真 RL → 腿+臂协调 | 末端轨迹 |
| **BeyondMimic** | Diffusion 组织技能 | RL 跟踪练技能库 | 潜运动表示 + 引导代价 |
| **RLT** | 冻结 VLA 语义表征 | 在线 RL 打磨对准/插入 | VLA 特征 → RL token |

共同原则：**不要让一种算法同时承担「理解任务」与「维持全身平衡」两件训练信号都贵的事**。

## 选型速查

| 你的情况 | 优先倾向 |
|----------|----------|
| 速度/姿态目标清晰，可仿真并行 | RL（± AMP/跟踪参考） |
| 奖励难写、示范易得、需精细接触 | IL → DP / ACT |
| 多物体、开放语言指令 | VLA（± 在线 RL 精修） |
| 移动底盘 + 手臂操作 | 分层：示范或 VLA 上层 + RL/WBC 下层 |
| 既要动态技能又要任务组合 | RL 技能库 + 生成模型组织（BeyondMimic 路线） |

## 工程实践

以移动取杯为例，先记录指令、选中物体、末端目标轨迹和实际轨迹。保留相同的初始姿态与物体布局，分开做两次回放。

1. **给定正确的末端轨迹**，比较静止与移动底盘下的跟踪误差和失衡次数。移动时才丢失目标，优先检查时延、坐标变换和全身跟踪。
2. **固定执行器和控制参数**，改变杯子与语言指令，分别记录选错物体、抓偏和抓偏后的恢复率。前者检验语义条件，后两者检验动作分布和纠偏数据。

## 常见误区与局限

这两次回放只能定位问题。选型仍要同时报告示范采集、仿真建模、真机重置和训练耗时。例如深蓝专栏的 RLT 插接案例把约 15 分钟的真机交互与约两小时的在线训练总耗时分开计算。


- **「运控=RL、操作=大模型」**：两者都可到关节层；差别在知识缺口与数据经济学。
- **「示范够就不需要 RL」**：示范多覆盖成功分布；扰动与偏差仍要 RL 或在线校正。
- **「VLA 可以端到端替代 WBC」**：全身平衡与低延迟跟踪仍常需专用运控层（见 [Loco-Manipulation](../tasks/loco-manipulation.md)）。

## 参考来源

- [都是机器人控制，为什么「走路」用 RL，「干活」却用 Transformer？](../../sources/blogs/wechat_shenlan_locomotion_rl_vs_manipulation_il_vla.md) — 深蓝具身智能《具身智能基础》专栏第 12 篇（2026-09-12 入库）
- [官网版全文与图注](https://www.shenlanxueyuan.com/news/detail/134)（2026-09-16），用于核对分类、组合案例与计时口径。
- 运控的参考动作与反馈信号见 [AMP](../../sources/papers/amp.md) 和 [BeyondMimic](../../sources/papers/beyondmimic_reading_arxiv_2508_08241.md)。
- 操作的示范、生成和语言条件分别见 [ALOHA / ACT](../../sources/papers/aloha_act_reading_arxiv_2304_13705_reading_teleop.md)、[Diffusion Policy](../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md) 与 [OpenVLA](../../sources/papers/openvla_reading_arxiv_2406_09246.md)。
- Ha et al., *UMI on Legs: Making Manipulation Policies Mobile with Manipulation-Centric Whole-body Controllers*

## 关联页面

- [RL vs IL](./rl-vs-il.md) — 监督信号与典型失败模式的双主干对照
- [机器人学习五大范式](./robot-learning-five-paradigms-taxonomy.md) — 按学习信号划分的 taxonomy
- [Reinforcement Learning](../methods/reinforcement-learning.md) — RL 方法展开
- [Imitation Learning](../methods/imitation-learning.md) — IL 方法展开
- [BeyondMimic](../methods/beyondmimic.md) — RL 跟踪 + 扩散组合技能
- [Diffusion Policy](../methods/diffusion-policy.md) — 操作多解性
- [VLA](../methods/vla.md) — 语义条件执行层
- [Loco-Manipulation](../tasks/loco-manipulation.md) — 全身任务域
- [Query：具身大模型分类学选型闭环](../queries/embodied-fm-taxonomy-loop.md) — 本页按「任务形态」分栈，那里按「模型家族（VLM→VLN→VLA→VLX→WM）」分层；先在闭环里定上层家族，再回本页决定下层用 RL 还是 IL
- [《具身智能基础》专栏地图](../overview/shenlan-embodied-ai-fundamentals-series.md) — 深蓝专栏父节点

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/9prT5Ds0paBthAiupFQTqA>
- [人形训练数据管线](../queries/humanoid-training-data-pipeline.md) — 从数据到范式分流的 checklist 视角

## 一句话记忆

> 走路常缺「怎么在接触里做出来」，干活还缺「看懂要做什么」——算法栈跟着 **知识缺口** 走，全身系统再用分层接口把 RL、示范与 VLA 各就各位。
