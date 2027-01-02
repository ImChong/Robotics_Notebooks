---
type: entity
tags:
  - paper
  - sim2real
  - humanoid
  - domain-randomization
  - polysim
status: complete
updated: 2027-01-02
arxiv: "2510.01708"
related:
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/freedof_sim2real_19_polysim-multi-simulator-humanoid-sim2real.md
sources:
  - ../../sources/papers/freedof_sim2real_19_polysim-multi-simulator-humanoid-sim2real.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "并行 IsaacSim/IsaacGym/Genesis 等多引擎训练，把随机化从参数层扩到动力学结构层。"
authors:
  - "Zixing Lei"
  - "Zibo Zhou"
  - "Sheng Yin"
  - "Yueru Chen"
  - "Qingyao Xu"
  - "Weixin Li"
  - "Yunhong Wang"
  - "Bowei Tang"
  - "Wei Jing"
  - "Siheng Chen"
---

# PolySim: bridging the sim-to-real gap for humanoid control via multi-simulator dynamics randomization

**PolySim: bridging the sim-to-real gap for humanoid control via multi-simulator dynamics randomization**（[arXiv:2510.01708](https://arxiv.org/abs/2510.01708)）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[19/44]**，归类 **域随机化**。

> 署名核对（2027-01-02）：[arXiv:2510.01708v3 作者元数据](https://arxiv.org/abs/2510.01708v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

并行 IsaacSim/IsaacGym/Genesis 等多引擎训练，把随机化从参数层扩到动力学结构层。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PolySim | Poly Simulator training | 多仿真器训练 |
| DR | Domain Randomization | 域随机化 |
| Sim2Real | Simulation to Real | 仿真到真机 |

## 为什么重要

- 文内 52.8% 跟踪成功率提升与真机人形零样本部署案例。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **域随机化** 节点。
- 开源结论：**待核实**（步骤 2.5，2026-09-20）。

## 流程总览

```mermaid
flowchart LR
    subgraph TC["TrainClient（学习器）"]
        CFG["统一训练配置<br/>scene / agent / task"] --> OBS["观测与奖励计算"]
        OBS --> NN["策略网络"]
        NN -->|"动作"| ACT["动作输出"]
        NN --> OPT["优化器更新"]
    end
    subgraph SR["Simulator Router"]
        PH["物理对齐<br/>Physics Harmonization"]
        API["接口翻译<br/>API Translation"]
        NUM["数值归一化<br/>Numerical Normalization"]
    end
    subgraph SS["SimServers（隔离进程，并行 rollout）"]
        E1["IsaacGym"]
        E2["IsaacSim"]
        E3["Genesis"]
        E4["MuJoCo 等"]
    end
    CFG -->|"统一初始化配置"| PH
    PH --> E1
    PH --> E2
    PH --> E3
    PH --> E4
    ACT -->|"GPU 直通 RPC/NCCL"| NUM
    NUM --> E1
    NUM --> E2
    NUM --> E3
    NUM --> E4
    E1 --> API
    E2 --> API
    E3 --> API
    E4 --> API
    API -->|"同形状 o, r, d, info"| OBS
```

图依据：论文 §III（A 训练-仿真隔离、B Simulator Router、C GPU 直通通信）、Fig.3 系统总览（Mode III）；箭头按 Fig.3 图注与正文归纳。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | arXiv 2025 |
| **文内章节** | 域随机化 |
| **要点** | 多异构仿真器并行 rollout + 结构层 DR。 |
| **开源** | **待核实** |


## 源码运行时序图

**不适用（待核实）** — 截至 2026-09-20 以项目页/论文 Code availability 为准；入库未核验可运行入口。


## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [19/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是「多异构仿真器并行 rollout + 结构层 DR」，对应证据是多引擎混训与单引擎训练在跨引擎 / 真机上的成功率对比。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **域随机化**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 收益取决于所选引擎之间的差异谱：引擎组合不同，结论不同；同 [20/44] Erez 的引擎差异表一起读才完整。 |
| **开源状态** | **待核实** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**当 gap 来自引擎近似而非仅参数时，多引擎训练比单引擎宽 DR 更对症。**

1. 文内角色：域随机化 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：多异构仿真器并行 rollout + 结构层 DR。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 局限与风险

表 I 同任务的未见 MuJoCo 中三训练引擎为 56.4%，单 Isaac Gym 为 50.0%；不同单引擎差异大，不能说多引擎配置对每格平均指标均最优。

## 工程实践

复现时先对齐关节参数、接触、控制周期与奖励、终止语义，然后记录模拟器混合比例以及未知引擎是否真的不进训练。真实部署展示不能替代正交的仿真对照组。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：通过多物理仿真引擎并行训练将域随机化扩展至动力学结构层面，旨在缩小人形机器人控制的 Sim2Real 迁移差距。
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：设计训练与仿真隔离架构及 Simulator Router，以统一观测动作接口并行调度 IsaacSim、IsaacGym 与 Genesis 等仿真器。

## 参考来源

- [freedof_sim2real_19_polysim-multi-simulator-humanoid-sim2real.md](../../sources/papers/freedof_sim2real_19_polysim-multi-simulator-humanoid-sim2real.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)
- [arXiv PDF](https://arxiv.org/pdf/2510.01708)：已通读方法部分（实验与附录以略读为准）：§III 方法（A/B/C）

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2510.01708)
- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
