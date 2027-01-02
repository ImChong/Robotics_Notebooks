---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r, awesome-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2507.21981"
venue: "IROS 2025"
summary: "The first unified, modular, open-source 3DGS-based simulation framework for Real2Sim2Real robot learning. Features a holistic Real2Sim pipeline that synthesizes hyper-realistic geometry and appearance of complex real-wor"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2507_21981_discoverse-efficient-robot-simulation-in.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
  - ../../sources/repos/discoverse.md
  - ../../sources/papers/lc_awesome_sim2real_noarxiv_084_discoverse-efficient-robot-simulation-in.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
  - ../../sources/papers/sa-2507-21981-discoverse-efficient-robot-simulation-in-complex_arxiv_2507_21981.md
  - ../../sources/sites/sa-2507-21981-discoverse-efficient-robot-simulation-in-complex-project.md
original:
  - ../../sources/papers/sa-2507-21981-discoverse-efficient-robot-simulation-in-complex_arxiv_2507_21981.md
authors:
  - "Yufei Jia"
  - "Guangyu Wang"
  - "Yuhang Dong"
  - "Junzhe Wu"
  - "Yupei Zeng"
  - "Haonan Lin"
  - "Zifan Wang"
  - "Haizhou Ge"
  - "Weibin Gu"
  - "Kairui Ding"
  - "Zike Yan"
  - "Yunjie Cheng"
  - "Yue Li"
  - "Ziming Wang"
  - "Chuxuan Li"
  - "Wei Sui"
  - "Lu Shi"
  - "Guanzhong Tian"
  - "Ruqi Huang"
  - "Guyue Zhou"
---

# DISCOVERSE

**DISCOVERSE: Efficient Robot Simulation in Complex High-Fidelity Environments** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 035/063** 篇，分组 **41 Gaussian Splatting-based Frameworks**。

> 署名核对（2027-01-02）：[arXiv:2507.21981v1 作者元数据](https://arxiv.org/abs/2507.21981v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

The first unified, modular, open-source 3DGS-based simulation framework for Real2Sim2Real robot learning. Features a holistic Real2Sim pipeline that synthesizes hyper-realistic geometry and appearance of complex real-world scenarios, paving the way for analyzing and bridging the Sim2Real gap

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- The first unified, modular, open-source 3DGS-based simulation framework for Real2Sim2Real robot learning. Features a holistic Real2Sim pipeline that synthesizes hyper-realistic geometry and appearance of complex real-world scenarios, paving the way for analyzing and bridging the Sim2Real gap
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
    subgraph BG["背景节点 Real2Sim（§IV-A）"]
        direction TB
        CAP["真实场景多视图采集<br/>+ LixelKity K1 激光扫描几何"] --> REC["3DGS 重建<br/>用扫描几何正则化辐射场"]
        IMG1["场景单图"] --> DL["DiffusionLight<br/>生成 HDR 环境光图"]
    end
    subgraph OBJ["交互节点 Real2Sim（§IV-B）"]
        direction TB
        SCAN["Artec Leo 激光扫描<br/>转台多次扫描并配准"] --> MESH["带纹理 mesh"]
        GEN["CLAY 3D 生成<br/>（单张真实图像条件）"] --> MESH
        MESH --> RELIGHT["Blender 预处理 PBR 重打光<br/>（使用 HDR 环境光图）"]
        RELIGHT --> M2G["Mesh-Gaussian transfer<br/>每个三角面初始化一个 Gaussian"]
    end
    DL --> RELIGHT
    M2G --> DUAL["交互物体 / 机器人：<br/>3DGS（.ply）视觉 + mesh（MJCF）物理 双表示"]
    REC --> SCENE["背景：仅 3DGS 渲染表示"]
    DUAL --> ENG["DISCOVERSE 引擎"]
    SCENE --> ENG
    subgraph ENGB["引擎（§III）"]
        direction LR
        R["3DGS tile-based 渲染<br/>RGB / 深度 / LiDAR"]
        P["MuJoCo 物理<br/>接触 / 力控 / 传感器"]
        ROS["ROS2 接口<br/>关节空间与笛卡尔空间 API"]
    end
    ENG --> ENGB
    ENGB --> DR["域随机化：视频叠加 / HSV 增强 / gamma"]
    DR --> IL["模仿学习数据（如 ACT）<br/>零样本 Sim2Real 部署"]
```

图依据：论文 §III 系统架构 / Fig.2、§IV Real2Sim 流水线 / Fig.3、§IV-C。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 035/063 |
| 分组 | 41 Gaussian Splatting-based Frameworks |
| 出处 | IROS 2025 |
| 论文 | <https://arxiv.org/abs/2507.21981> |

## 核心机制（归纳）

DISCOVERSE 将 MuJoCo 的物理步进与 3DGS 多视角渲染接入同一个示范采集环境。

## 评测与指标

表 II、III 在 AIRBOT Play 上分别以 100 和 2,000 条仿真示范训练 ACT 与 DP，每任务实机测 50 次。图像增强后两者平均 86.5% 和 86.0%，无增强时为 55% 和 56%。650 FPS 是五路 640×480 RGB-D 的合计渲染吞吐。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-r2s2r-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

对 AIRBOT Play 的验证显示图像增强对仿真策略上真机的成功率影响显著。

- 记录每个策略的示范样本量和真机试验数。
- 按相机数、分辨率和仿真物理子步报告吞吐。
- 从公开的放杯状态机校验动作和观测接口。

## 原文核对

通读正文第 I–VII 节、表 I–III 与图 1–6。

[论文 PDF](https://arxiv.org/pdf/2507.21981v1) · [原文归档](../../sources/papers/sa-2507-21981-discoverse-efficient-robot-simulation-in-complex_arxiv_2507_21981.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as place_coffeecup.py
  participant N as SimNode
  participant S as SimulatorBase
  participant M as MuJoCo
  participant O as 观测与奖励
  E->>N: 初始化配置并按任务状态机产生目标动作
  N->>S: step 提交动作
  S->>M: 每个子步 updateControl 后 mj_step
  S->>S: 处理终止、重置与按需渲染
  S->>O: 生成观测、特权观测和奖励
  O->>E: 返回任务循环
```

图覆盖公开的 AIRBOT Play 放杯示例。仿真按 decimation 执行物理子步，按配置和渲染周期输出图像。

> 核对依据（2026-12-09）：[`discoverse-dev/DISCOVERSE@d67f47c0`](https://github.com/discoverse-dev/DISCOVERSE/tree/d67f47c084aba0e0cf422a8725235f8b9238655a) · [`README.md`](https://github.com/discoverse-dev/DISCOVERSE/blob/d67f47c084aba0e0cf422a8725235f8b9238655a/README.md)、[`examples/tasks_airbot_play/place_coffeecup.py`](https://github.com/discoverse-dev/DISCOVERSE/blob/d67f47c084aba0e0cf422a8725235f8b9238655a/examples/tasks_airbot_play/place_coffeecup.py)、[`discoverse/robots_env/airbot_play_base.py`](https://github.com/discoverse-dev/DISCOVERSE/blob/d67f47c084aba0e0cf422a8725235f8b9238655a/discoverse/robots_env/airbot_play_base.py)、[`discoverse/envs/simulator.py`](https://github.com/discoverse-dev/DISCOVERSE/blob/d67f47c084aba0e0cf422a8725235f8b9238655a/discoverse/envs/simulator.py)。

## 工程实践

把场景渲染吞吐、自动示范采集速度和真机任务成功率分别验收，固定相机配置及训练样本量。

## 常见误区与局限

渲染与物理仿真各有更新周期，五路图像的汇总 FPS 和单相机更新率要分别解读。

## 关联页面

- [Real2Sim2Real纵深路线](../../roadmap/depth-real2sim.md) · 对应 Stage 4。
- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2507-21981-discoverse-efficient-robot-simulation-in-complex_arxiv_2507_21981.md)
- [官方项目页核对](../../sources/sites/sa-2507-21981-discoverse-efficient-robot-simulation-in-complex-project.md)
- [DISCOVERSE 源码归档](../../sources/repos/discoverse.md)（<https://github.com/discoverse-dev/DISCOVERSE>）

- [`sources/papers/sun_awesome_r2s2r_2507_21981_discoverse-efficient-robot-simulation-in.md`](../../sources/papers/sun_awesome_r2s2r_2507_21981_discoverse-efficient-robot-simulation-in.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2507.21981>
- [`sources/papers/lc_awesome_sim2real_noarxiv_084_discoverse-efficient-robot-simulation-in.md`](../../sources/papers/lc_awesome_sim2real_noarxiv_084_discoverse-efficient-robot-simulation-in.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- [arXiv PDF](https://arxiv.org/pdf/2507.21981)：已通读方法部分（实验与附录以略读为准）：§III 系统架构（引擎、资产、传感器）、§IV Real2Sim 流水线（含域随机化），§V 实验略读

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2507.21981)
