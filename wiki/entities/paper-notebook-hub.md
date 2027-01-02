---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2027-01-02
arxiv: "2505.07294"
venue: "2025.05"
summary: "HuB：列入 Paper Notebooks progress 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/fddc_arxiv_2608_00500.md
sources:
  - ../../sources/papers/humanoid_pnb_hub.md
  - ../../sources/papers/fddc_arxiv_2608_00500.md
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ./paper-fddc.md
authors:
  - "Tong Zhang"
  - "Boyuan Zheng"
  - "Ruiqian Nai"
  - "Yingdong Hu"
  - "Yen-Jen Wang"
  - "Geng Chen"
  - "Fanqi Lin"
  - "Jiongye Li"
  - "Chuye Hong"
  - "Koushil Sreenath"
  - "Yang Gao"
---

# HuB

**HuB: Learning Extreme Humanoid Balance** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **progress 待深读** 清单（分类：04_Loco-Manipulation_and_WBC）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

> 署名核对（2027-01-02）：[arXiv:2505.07294v2 作者元数据](https://arxiv.org/abs/2505.07294v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

HuB 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在深读笔记写出来之前，本页只保留分类位置与原文入口；方法模块与数据流见下方「流程总览」（仅依据论文方法部分，不含实验结论）。

## 流程总览

```mermaid
flowchart TD
    V["视频片段 → WHAM 估计人体姿态（SMPL 格式）"] --> R1
    subgraph REF["§3.2 参考动作精修"]
        R1["SMPL 初始化重定向（用 SMPL 欧拉角初始化人形关节）"] --> R2["接地脚修正：单腿相调整全局根位置，脚不滑动"]
        R2 --> R3["质心滤波：地面投影质心偏离支撑脚中心 >0.2 m 的轨迹丢弃"]
        R3 --> R4["过渡稳定：延长动作前后的双脚支撑阶段"]
    end
    R4 --> T
    subgraph POL["§3.3 平衡感知策略学习"]
        T["教师策略：PPO + 特权观测<br/>放松参考跟踪（σ=0.6 m）+ 平衡塑形奖励（质心 / 足接触不匹配惩罚 / 双脚过近惩罚）"]
    end
    subgraph ROB["§3.4 Sim-to-real 鲁棒性训练"]
        P1["高频推力扰动（教师训练：每 1 s、至多 0.5 m/s）"]
        P2["局部参考跟踪：舍弃里程计，参考根对齐当前根位姿"]
        P3["IMU 中心观测扰动：根朝向欧拉角加 OU 噪声，再由其计算全部观测"]
    end
    P1 --> T
    T --> S["学生策略：DAgger 蒸馏，仅用机载观测"]
    P2 --> S
    P3 --> S
    S --> PD["输出目标关节角 → PD 控制器"]
    PD --> D["部署 Unitree G1（仿真训练后真机）"]
```

图依据：论文 §3.1 Overall Pipeline、§3.2-§3.4、Fig.2

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC |
| 深读状态 | 待撰写（[progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)） |
| 计划文件夹 | `papers/04_Loco-Manipulation_and_WBC/HuB__Learning_Extreme_Humanoid_Balance` |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**HuB（Learning Extreme Humanoid Balance）在本库被挂在 loco-manipulation/WBC 分类下，作为「极限平衡」方向的待读条目存在，实质内容尚未写入。**

- 唯一的方向线索来自标题与分类：极限平衡问题，归入 **04_Loco-Manipulation_and_WBC**，与全身控制主线同族。
- 「极限平衡」如何定义、用什么任务与指标衡量，本页均无依据，不应据此下效果判断。
- 与同分类多数条目不同，本页的深读进度追踪指向 **progress.json** 而非 PROGRESS.md，后续 ingest 时注意来源差异。
- 计划文件夹路径已定，笔记完成后应把本页补成完整摘要并重写本节。

## 与其他工作对比

- 与 [paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md)、[paper-fddc](./paper-fddc.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [FDDC](./paper-fddc.md) — 可部署动态 CoM 单腿平衡；文中以 HuB 为「特权平衡→蒸馏上真机」对照（arXiv:2608.00500）

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)：了解基于奖励的策略学习。
- [策略优化](../methods/policy-optimization.md)：了解策略训练与优化。

## 参考来源

- [humanoid_pnb_hub.md](../../sources/papers/humanoid_pnb_hub.md)
- [Robot Learning Paper Notebooks · progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)
- [FDDC（arXiv:2608.00500）](../../sources/papers/fddc_arxiv_2608_00500.md) — 极限/单腿平衡对照与基准
- [arXiv PDF](https://arxiv.org/pdf/2505.07294)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 Learning Framework（3.1-3.4）、Fig.2；§2 相关工作与 §4 实验略读

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- [FDDC 论文实体](./paper-fddc.md)
