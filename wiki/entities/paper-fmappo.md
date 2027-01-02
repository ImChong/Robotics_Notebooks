---
type: entity
tags: [paper, multi-robot, navigation, sim2real]
status: complete
updated: 2027-01-02
arxiv: "2609.14567"
summary: "FMAPPO（arXiv:2609.14567）：2D LiDAR + 任务状态去中心化 MAPPO；仿真 +106% 交付；真机暴露频率/通信 sim-to-real 差。"
original: ../../sources/papers/fmappo_arxiv_2609_14567.md
sources:
  - ../../sources/papers/fmappo_arxiv_2609_14567.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md
related:
  - ../overview/embodied-resources-10-papers-technology-map.md
  - ../tasks/manipulation.md
authors:
  - "Abdalwhab Bakheet Mohamed Abdalwhab"
  - "Giovanni Beltrame"
  - "David St-Onge"
---

# FMAPPO：工厂多机任务分配与导航

**FMAPPO**（[arXiv:2609.14567](https://arxiv.org/abs/2609.14567)）——2D LiDAR + 任务状态去中心化 MAPPO；仿真 +106% 交付；真机暴露频率/通信 sim-to-real 差。

> 署名核对（2027-01-02）：[arXiv:2609.14567v1 作者元数据](https://arxiv.org/abs/2609.14567v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**2D LiDAR + 任务状态去中心化 MAPPO。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FMAPPO | 工厂多机任务分配与导航 | 本文方法简称 |
| VLA | Vision-Language-Action | 视觉-语言-动作（若适用） |
| Sim2Real | Simulation to Reality | 仿真到真机迁移（若适用） |

## 为什么重要

- 纳入 [2026-09-15 十篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md) 索引。
- 公众号推荐跟踪方向之一。

## 流程总览

```mermaid
flowchart TD
    L["LiDAR 扫描<br/>(下采样, 超量程截断, 归一化到 0-1)"] --> C1["LiDAR 分支: 3 个 Conv1D 块<br/>(ReLU + MaxPool)"]
    C1 --> C2["全连接 + ReLU + LayerNorm<br/>得到 LiDAR 嵌入"]
    C2 --> AG["与自身位置、速度拼接<br/>Agent encoder -> agent 嵌入"]
    M["机器"] --> ME["各实体独立 encoder<br/>(FC + ReLU + LayerNorm)"]
    S["存储区"] --> ME
    N["其他机器人"] --> ME
    AG --> ATT["每类实体一个 Multi-head Attention<br/>agent 嵌入为 query, 实体嵌入为 key/value"]
    ME --> ATT
    ATT --> CAT["agent 嵌入 + 3 个 context 向量拼接<br/>= 观测嵌入"]
    CAT --> ACT["Actor: 3 个 FC 块 + 线性层输出动作均值<br/>(log std 为可学习参数)"]
    ACT --> ACTION["连续 x/y 线速度指令<br/>(训练时高斯采样, 评估时取均值)"]
    CAT -->|对每个机器人并行编码| CRIT["集中式 Critic: 可学习 query 的 Multi-head Attention<br/>聚合全局状态 -> LayerNorm -> 3 个 FC 块 -> 状态价值"]
    CRIT -.->|"仅训练期 (CTDE), 指导 Actor"| ACT
    ACTION --> DEP["真机部署: FMAPPO Wrapper<br/>订阅 ROS 话题构造观测, 推理并发布速度指令<br/>(去中心化, Zenoh 通信)"]
```

图依据：论文 §IV-A（Fig. 1）、§IV-B、§IV-E（Fig. 4）。

## 核心原理（方法）

任务场景是工厂 **多机器人多机台看护（multi-machine tending）**：若干移动机器人要自己决定「去服务哪台机床」并安全导航过去。论文的立场是 **去中心化**——不设中央调度器，每台机从本地观测决策：

| 组件 | 内容 | 为什么这样设计 |
|------|------|----------------|
| **特征融合** | **2D LiDAR** 测量 + **任务相关状态** 在同一网络内融合 | 这是 FMAPPO 相对 MAPPO 的唯一结构增量：避障信息与任务分配信息共享表示，而不是分两个模块各判各的 |
| **算法骨干** | MAPPO（多智能体 PPO） | 沿用成熟骨干，把变量控制在「融不融合特征」这一轴上 |
| **决策形态** | 去中心化任务分配 + 导航 | 加机器人不必重构联合动作空间；代价是全局最优性没有保证 |
| **落地管线** | 高保真仿真 + **ROS2** → 移动操作平台真机 | 实验中 **机械臂关闭**，只验证移动与任务分配这一层 |
| **部署参数** | 显式考察 **指令更新频率** 敏感性 | 真机上控制频率受通信与算力限制，这一条决定策略是否真能部署 |

**读法：** 论文做的是 **工程可用性** 论证而非算法新颖性论证——所以「机械臂关闭」「频率敏感性」这两条限定条件，和成功率数字同样重要。

## 工程实践

| 项 | 内容 |
|----|------|
| 开源 | **待发布** |
| 复现 | 若有官方仓库，从 README 环境 → 数据 → 训练/评测顺序推进 |

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

### 仿真对照（vs MAPPO / SMAPPO，论文报告 effect size 大）

| 指标 | vs MAPPO | vs SMAPPO | 读法 |
|------|----------|-----------|------|
| 零件 **交付** | **+106%** | **+21%** | 提升最大的一项；相对 SMAPPO 只 +21%，说明 SMAPPO 已捕到部分收益 |
| 零件 **收集** | **+48%** | **+11%** | 同上趋势，量级更小 |
| **机台利用率** | **+31 pp** | **+10 pp** | 百分点，不是百分比——这是工厂侧最关心的产出指标 |
| **碰撞** | **−18%** | **−15%** | 安全侧收益在两个基线上接近，说明主要来自 LiDAR 特征进网 |
| **安全分** | **+14 pp** | **+6 pp** | 与碰撞率配对读，避免单看一项 |

### 真机

- 去中心化策略可协调多机服务多机台，在 **真实感知与控制约束** 下保持安全运行。
- **机械臂关闭**：本文验证的是移动 + 任务分配层，不含实际取放。
- **指令更新频率** 被单列为敏感性变量——部署前必须在目标通信栈上重测。

**验收提醒：** 上述百分比全部来自 **仿真** 对照；真机侧 abstract 未给量化表，本页也不补。跨论文引用时注意 **pp（百分点）与 %（相对提升）不是一回事**，交付 +106% 与利用率 +31 pp 不可并列成同一列。

## 与其他工作对比

> 下表只做 **定位对照**：前两行是论文自带的同协议基线（同任务、同仿真环境，可比），其余是路线定位，**不共享评测协议**。

| 对照 | 差异读法 |
|------|----------|
| **MAPPO**（基线） | 不做 LiDAR 与任务状态的特征融合；FMAPPO 的全部结构增量就在这里，交付 **+106%** 即这一条的代价换来的 |
| **SMAPPO**（基线） | 更强的对照，已部分利用感知信息；FMAPPO 相对它只 **+21%** 交付、**+6 pp** 安全分——这才是「融合」本身的净收益，比 +106% 更该作为选型依据 |
| **中央调度 + 单机导航**（工厂默认做法） | 分配由中央求解器给、导航各跑各的；FMAPPO 把两件事合进一个去中心化策略。取舍是失去全局最优与可解释调度，换来扩展性与对局部扰动的反应 |
| [MARL](../methods/marl.md) / [CTDE vs 去中心化](../comparisons/ctde-vs-decentralized-marl.md) | 定位入口：本文属 **CTDE 训练、去中心化执行** 一支；读该对比页可看清「执行期不通信」在本任务里意味着什么 |
| [PPO](../methods/ppo.md) | **骨干而非竞品**：FMAPPO 的改动在观测融合，不在优化算法；换 PPO 变体不改变本文主张 |
| [Sim2Real](../concepts/sim2real.md) | 本文的 sim-to-real 走的是 **高保真仿真 + ROS2 同栈** 路线，不做域随机化或真机微调叙事；**指令更新频率** 是它暴露出的具体 gap 项，可对照该页的路线分类读 |

## 结论

**FMAPPO 的核心贡献需与重建/仿真指标分开读；开源状态为 **待发布**（截至 2026-09-15）。**

1. 先核对项目页与仓库是否已更新（尤其待发布项）。
2. 读数时区分仿真主结果与真机/feasibility 子集。
3. 交叉对比同盘点内相关工作，避免孤立引用单点数字。

## 局限与风险

- 结论范围以 arXiv 与项目页为准；待发布代码无法独立验数。

## 关联页面

- [十篇资源技术地图](../overview/embodied-resources-10-papers-technology-map.md)

## 参考来源

- [FMAPPO 论文摘录](../../sources/papers/fmappo_arxiv_2609_14567.md)
- [具身智能小站 2026-09-15 盘点](../../sources/blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md)
- [arXiv PDF](https://arxiv.org/pdf/2609.14567)：已通读方法部分（实验与附录以略读为准）：§III 问题形式化、§IV 方法（A FMAPPO 编码器与 actor/critic、B 观测/奖励/动作、C 仿真、D/E 真机平台与部署架构）

## 推荐继续阅读

- 论文 PDF：<https://arxiv.org/pdf/2609.14567>
