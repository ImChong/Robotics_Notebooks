---
type: entity
tags:
  - paper
  - humanoid
status: complete
original: ../../sources/papers/isomorphic-teleop-skill-routing-humanoid_arxiv_2610_26169.md
updated: 2026-12-12
arxiv: "2610.26169"
project_id: isomorphic-teleop-skill-routing-humanoid
related:
  - ../overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
sources:
  - ../../sources/papers/isomorphic-teleop-skill-routing-humanoid_arxiv_2610_26169.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md
summary: "G1Exo 组合操作：基于同构遥操作与独立技能路由的组合式人形操作（arXiv:2610.26169）：提出共享专家池、左右臂独立语义路由的扩散策略；设计 G1Exo 同构外骨骼直接采集关节级接触操作数据，并通过语义调度器交替执行操作与身体重定位。"
---

# G1Exo：同构遥操作与独立技能路由 / Compositional Humanoid Manipulation through Isomorphic Teleoperation and Independent Skill Routing

**G1Exo 组合操作**（*Compositional Humanoid Manipulation through Isomorphic Teleoperation and Independent Skill Routing*，[arXiv:2610.26169](https://arxiv.org/abs/2610.26169)）收录于 senlanke「具身运控lab」10-19–10-23 前沿论文动态（人形/四足）。本页以 [arXiv v1 全文](https://arxiv.org/pdf/2610.26169v1) 为准；周报仅为发现线索。

## 一句话定义

**G1Exo 组合操作：基于同构遥操作与独立技能路由的组合式人形操作——提出共享专家池、左右臂独立语义路由的扩散策略；设计 G1Exo 同构外骨骼直接采集关节级接触操作数据，并通过语义调度器交替执行操作与身体重定位。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |

## 为什么重要

- 周报所述待解决的问题：分别采集的左右臂技能难以自由组合，而为每种双臂技能组合重新示范成本过高。

## 流程总览

```mermaid
flowchart TD
    subgraph DATA["数据采集：G1Exo 同构外骨骼"]
        EXO["操作者佩戴 G1Exo<br/>14 个关节编码器 + 2 个扳机编码器（RS-485，100 Hz）"] --> MAPJ["关节角直接映射到 G1 对应关节<br/>扳机 → 夹爪开度；VIVE Tracker → 底盘移动"]
        MAPJ --> DEMO["全身接触操作演示<br/>+ 单臂技能标注"]
    end
    DEMO -.->|"训练 HS-MoDP"| POL
    INS["自然语言指令 g + 头部图像 I_t + 任务进度 ξ_t"] --> VLM["冻结 VLM 语义调度器 G<br/>选择 (底盘技能 b, 左臂技能 s_L, 右臂技能 s_R)"]
    VLM -->|"臂技能文本描述"| CLIP["冻结 CLIP 文本编码器 → 技能嵌入 u_a"]
    CLIP --> SE["共享技能编码器 S_ϕ（左右臂分别带可学习 query）<br/>上下文：头部相机 + 本臂腕部相机 + 指令嵌入 → z_a"]
    SE --> POL
    subgraph POL["HS-MoDP：MoE 扩散策略"]
        direction TB
        STL["左臂动作流"] --> RL["左臂独立路由器 → 共享专家池 (top-k)"]
        STR["右臂动作流"] --> RR["右臂独立路由器 → 共享专家池 (top-k)"]
        RL --> HL["左臂输出头"]
        RR --> HR["右臂输出头"]
    end
    POL --> CH["动作块 A_t ∈ R^(H×16)<br/>双臂关节指令 + 夹爪指令"]
    CH --> EXE["执行配置的前缀后重新规划（滚动时域）"]
    VLM -->|"底盘技能"| LOC["既有运动控制器：重定位"]
    EXE -.->|"VLM 判定完成后切换"| LOC
    LOC -.->|"完成后恢复操作"| VLM
```

图依据：论文 §III（G1Exo）、§IV-A–E / Fig. 3、式 1–6。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.26169](https://arxiv.org/abs/2610.26169) · [PDF](https://arxiv.org/pdf/2610.26169) |
| **作者（arXiv）** | Yiming Wang, Peixian Yang, Lifeng Zhuo, Lai Wei, Xinling Du, Kun Song, Weiming Wang, Daolin Ma |
| **机构（论文首页）** | 上海交通大学、香港大学、Xense Robotics、复旦大学 |
| **arXiv 评论栏** | （无） |
| **开源** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-10-26） |
| **周报所述创新点** | 提出共享专家池、左右臂独立语义路由的扩散策略；设计 G1Exo 同构外骨骼直接采集关节级接触操作数据，并通过语义调度器交替执行操作与身体重定位。 |

## 源码运行时序图

**暂无可核对的实现。** 原文第 I 节将 G1Exo 硬件设计及 HS-MoDP 代码发布列为审稿后的计划；目前未定位可对齐此论文的团队仓库。本页流程图为论文机制，不是运行时序。

## 工程实践

明确区分采集接口和部署策略：采集时通过同构外骨骼直接控制关节；部署时 HS-MoDP 依据各臂语义条件分别选择共享专家的组合，VLM 调度器验证当前技能是否完成再切换到重定位或下一段操作。比较不同策略时既要固定采集接口，也要单列各接口数据。

## 实验与评测

表 I：真机 Unitree G1 上，HS-MoDP 的七个双臂组合为 60%–85%，对照大多为 0%，其中 π0.5 双臂提篮报告 5%。图 6 的操作者评估是另一实验：每接口、每任务 10 名操作者各 10 次。表 II：完整柜体流程中，同一 HS-MoDP 使用 G1Exo 数据成功率 65%，用 VR-IK 数据为 35%；这不是上述七项技能组合的平均结果。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见 [人形/四足周报技术地图](../overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md)，按方向浏览同期论文 |
| **开源状态** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布） |

## 结论

**G1Exo 组合操作：基于同构遥操作与独立技能路由的组合式人形操作。**

1. 当前结论依据 v1 论文；复现仍需等待可核对的硬件图纸、训练与部署实现。
2. 指标须连同实验条件解读。
3. 关注 arXiv 版本更新与代码发布。

## 局限与风险

按指令切换阶段仍依赖任务完成判定；双臂共同提篮的成功率低于任一单臂基本技能，说明共享负载的协调不能由独立技能的成功率推断。样本与环境固定，不能外推至任意动态场景或操作者。

## 关联页面

- [senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map](../overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)

## 参考来源

- [isomorphic-teleop-skill-routing-humanoid_arxiv_2610_26169.md](../../sources/papers/isomorphic-teleop-skill-routing-humanoid_arxiv_2610_26169.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)
- [arXiv:2610.26169](https://arxiv.org/abs/2610.26169)
- [arXiv PDF](https://arxiv.org/pdf/2610.26169)：已通读方法部分（实验与附录以略读为准）：§I–IV（引言、相关工作、G1Exo 硬件、HS-MoDP 的问题表述/技能条件化/独立路由/训练目标/技能调度）

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.26169)
