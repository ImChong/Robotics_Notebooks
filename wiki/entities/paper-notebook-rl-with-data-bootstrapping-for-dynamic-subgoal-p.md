---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2506.02206"
summary: "安全、实时导航是人形应用的基础，但现有双足导航框架常难以平衡计算效率与稳定行走所需的精度。本文提出一个分层框架，持续生成动态子目标引导机器人穿越杂乱环境：高层 RL 规划器在机器人中心坐标系里选子目标，低层基于 MPC 的规划器产出鲁棒行走步态去到达这些子目标。为加速并稳定训练，引入一种数据自举（data bootstrapping）技术——借基于模型的导航方法生成多样、信息丰富的数据集。在 Agility Digit 人形上、多种随机障碍场景仿真验证：相比原模型法与其它学习法，成功率与适应性显著提升。"
original: ../../sources/papers/humanoid_pnb_rl-with-data-bootstrapping-for-dynamic-subgoal-p.md
sources:
  - ../../sources/papers/humanoid_pnb_rl-with-data-bootstrapping-for-dynamic-subgoal-p.md
related:
  - ../overview/paper-notebook-category-08-navigation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Reinforcement Learning with Data Bootstrapping for Dynamic Subgoal Pursuit in Humanoid Robot Navigation

**Reinforcement Learning with Data Bootstrapping for Dynamic Subgoal Pursuit in Humanoid Robot Navigation** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：08_Navigation），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

安全、实时导航是人形应用的基础，但现有双足导航框架常难以平衡计算效率与稳定行走所需的精度。本文提出一个分层框架，持续生成动态子目标引导机器人穿越杂乱环境：高层 RL 规划器在机器人中心坐标系里选子目标，低层基于 MPC 的规划器产出鲁棒行走步态去到达这些子目标。为加速并稳定训练，引入一种数据自举（data bootstrapping）技术——借基于模型的导航方法生成多样、信息丰富的数据集。在 Agility Digit 人形上、多种随机障碍场景仿真验证：相比原模型法与其它学习法，成功率与适应性显著提升。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| Dynamic Subgoal | 动态子目标，随情境持续更新的中间目标 |
| Hierarchical | 分层，高层规划 + 低层控制 |
| MPC | Model Predictive Control，模型预测控制 |
| Data Bootstrapping | 数据自举，用模型法生成训练数据 |
| Robot-Centric Frame | 机器人中心坐标系 |
| Digit | Agility Robotics 的双足人形 |

## 为什么重要

- **RL+MPC 分层**是导航兼顾"智能选路"与"稳定执行"的务实组合；
- **数据自举**用现成模型法解决 RL 冷启动，是低成本提效手段；
- **动态子目标**比一次性全局规划更适应杂乱动态环境；
- 与 NavDP、社交导航等共同丰富人形导航的方法谱。

## 流程总览

```mermaid
flowchart TD
    subgraph BOOT["数据自举（训练期）"]
        X["RRT-LMPC 专家控制器<br/>RRT 生成子目标 + 线性 LIP-MPC"] --> DS["离线示范数据集<br/>10,000 条状态-动作"]
        DS --> RB["SAC 回放池<br/>初期 80% 离线 + 20% 在线<br/>逐步降到 100% 在线"]
        ON["MuJoCo 中 Digit 在线交互"] --> RB
    end
    RB -. 训练 .-> HI
    subgraph HL["高层：RL 子目标规划器（SAC）"]
        ST["状态：64×64 局部占据栅格<br/>+ CoM 状态、支撑脚、目标距离/朝向等"] --> HI["Actor：CNN 提取地图特征<br/>拼接其余状态后经全连接层<br/>输出高斯策略"]
        HI --> SG["动态子目标 (d_c, φ_c)<br/>机器人中心极坐标，每步一次"]
    end
    subgraph LL["低层：LIP 线性 MPC 步态规划"]
        SG --> MP["φ_c 映射为转向率 ω<br/>线性约束二次规划 LCQP"]
        MP --> FP["落脚点 (f_x, f_y) 与转向率 ω<br/>更新频率 ≥20 Hz"]
    end
    FP --> RO["Digit 行走<br/>反馈 CoM 状态与局部地图"]
    RO --> ST
```

图依据：论文 §II-A / §II-B / §III Data Bootstrapping / Fig. 2

## 核心机制

1. **分层 RL+MPC 导航**：高层动态子目标 + 低层鲁棒步态；
2. **机器人中心子目标**：贴合双足局部决策；
3. **数据自举**：借模型法生成数据，加速稳定 RL 训练；
4. **Digit 验证**：杂乱随机障碍场景成功率/适应性优于模型法与其它学习法。

方法拆解（深读笔记小节）：分层：RL 子目标 + MPC 步态；数据自举（加速稳定训练）；评测；🧭 整体流程（mermaid）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

双足导航要**安全 + 实时**，但： - 难**平衡计算效率与稳定行走精度**； - 杂乱环境需**动态**调整路径； - RL 直接训练**慢且不稳**。

论文要：一个**高效、稳定、适应杂乱环境**的分层导航框架。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 08_Navigation |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/RL_with_Data_Bootstrapping_for_Dynamic_Subgoal_Pursuit_in_Humanoid_Navigation/RL_with_Data_Bootstrapping_for_Dynamic_Subgoal_Pursuit_in_Humanoid_Navigation.html> |
| arXiv | <https://arxiv.org/abs/2506.02206> |
| 作者 | Chengyang Peng、Zhihao Zhang、Shiting Gong、Sankalp Agrawal、Keith A. Redmill、Ayonga Hereid（OSU） |
| 发表 | 2025 年 6 月 |
| 笔记阅读日期 | 2026-06-21 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**这是一篇务实分工的工作：让 RL 只负责「往哪走」的动态子目标，把「怎么稳稳走过去」整段交给 MPC，再用模型法生成的数据给 RL 冷启动。**

- 起作用的是两件事：**分层结构** 避开了端到端 RL 直接学稳定步态的难度；**数据自举** 借现成的基于模型导航方法生成多样、信息丰富的数据集，化解 RL 训练慢且不稳的冷启动问题。
- 子目标定义在 **机器人中心坐标系**，贴合双足的局部决策；相比一次性全局规划更适应杂乱、动态变化的环境。
- 适用边界：验证是在 Agility Digit 上、多种随机障碍场景的 **仿真** 中完成的，成功率与适应性优于原模型法及其它学习法——本页未记录真机结果。
- 框架上限受低层 MPC 约束：高层 RL 选得再好，也只能在 MPC 能稳定执行的子目标集合内起作用。
- 本页为 **深读笔记编译** 的笔记摘要，量化 benchmark 与消融以笔记页和论文 PDF 为准。

## 与其他工作对比

- 与 [paper-notebook-category-08-navigation](../overview/paper-notebook-category-08-navigation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，对照腿足移动任务。

## 关联页面

- 分类父节点：[paper-notebook-category-08-navigation](../overview/paper-notebook-category-08-navigation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_rl-with-data-bootstrapping-for-dynamic-subgoal-p.md](../../sources/papers/humanoid_pnb_rl-with-data-bootstrapping-for-dynamic-subgoal-p.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/RL_with_Data_Bootstrapping_for_Dynamic_Subgoal_Pursuit_in_Humanoid_Navigation/RL_with_Data_Bootstrapping_for_Dynamic_Subgoal_Pursuit_in_Humanoid_Navigation.html>
- 论文：<https://arxiv.org/abs/2506.02206>
- [arXiv PDF](https://arxiv.org/pdf/2506.02206)：已通读方法部分（实验与附录以略读为准）：§I 引言、§II 分层导航框架（§II-A RL 子目标规划器、§II-B LIP 线性 MPC）、§III 数据自举训练；§IV 仿真结果仅略读

## 推荐继续阅读

- [机器人论文阅读笔记：Reinforcement Learning with Data Bootstrapping for Dynamic Subgoal Pursuit in Humanoid Robot Navigation](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/RL_with_Data_Bootstrapping_for_Dynamic_Subgoal_Pursuit_in_Humanoid_Navigation/RL_with_Data_Bootstrapping_for_Dynamic_Subgoal_Pursuit_in_Humanoid_Navigation.html)
