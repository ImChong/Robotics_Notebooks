---
type: overview
tags: [overview, survey, vla, active-perception, cross-embodiment, sim2real, technology-map]
status: complete
updated: 2026-12-10
related:
  - ../entities/paper-recmorph.md
  - ../entities/paper-activescale.md
  - ../entities/paper-real-time-expo-ft.md
  - ../entities/paper-fierce.md
  - ../entities/paper-deformsmith.md
  - ../entities/paper-intermash.md
  - ../entities/paper-wetrobo.md
  - ../entities/paper-strucphysvideo.md
  - ../entities/paper-fpsa-r2s2r.md
  - ../methods/vla.md
  - ../queries/cross-embodiment-transfer-strategy.md
original:
  - ../../sources/papers/recmorph_arxiv_2609_18359.md
  - ../../sources/papers/activescale_arxiv_2609_18514.md
sources:
  - ../../sources/papers/recmorph_arxiv_2609_18359.md
  - ../../sources/papers/activescale_arxiv_2609_18514.md
  - ../../sources/sites/activescale.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_perception_action_transfer_2026-09-17.md
  - ../../sources/raw/wechat_embodied_station_9_papers_perception_action_transfer_2026-09-17.md
summary: "具身智能小站 2026-09-17 九篇盘点：跨形态控制、主动感知、实时 VLA、专才 RL、可变形/功能保持数据、跨手抓取、湿实验 agent 与物理视频 WM 四条阅读线。"
---

# 感知–动作–迁移：9 篇论文阅读坐标

> **本页定位**：为 [具身智能小站 · 9 篇盘点](https://mp.weixin.qq.com/s/w6w1FzL2FG7vlFa27UYE6w)（2026-09-17）提供按问题组织的阅读坐标。下文的工程对照以 RecMorph v1 和 ActiveScale v2 两篇已通读论文为锚；其余七篇保留目录入口，并非本次逐篇全文复核。公众号网页本次无法读取，库内存档只含导读和结构化索引，不标为通读。

## 一句话定义

这张地图以感知、执行、迁移和系统集成为索引，帮助先找到瓶颈，再到对应论文核对实验和可用资源。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| GMC | Generalized Morphology Control | 跨形态共享控制 |
| R2S2R | Real-to-Sim-to-Real | 真机–仿真–真机闭环 |
| WM | World Model | 视频/动力学世界模型 |

## 为什么重要

- 公众号把 9 篇放在「看 → 做 → 迁」同一叙事；方向跨度大，需要横切面索引。
- **9 篇各有一页**，可逐篇点开核对迁移设定与实验。
- RecMorph / EXPO-FT 已于同日 arXiv 批量入库，本专辑补公众号溯源与交叉阅读线。

## 流程总览

```mermaid
flowchart TB
  subgraph SEE["如何看"]
    AS[ActiveScale 主动感知 VLA]
    SP[StrucPhysVideo 物理视频 WM]
  end
  subgraph DO["如何做"]
    RT[Real-Time EXPO-FT 实时 edit]
    FI[FIERCE progress-failure 专才]
    WR[WetRobo agent 现场适配]
  end
  subgraph MOVE["如何迁移"]
    RM[RecMorph 拓扑跨形态控制]
    IM[InterMASH 跨手抓取几何]
    DS[DeformSmith 可变形资产]
    FP[FPSA 功能保持 R2S2R]
  end
  SEE --> DEP[可部署闭环]
  DO --> DEP
  MOVE --> DEP
```

## 分组索引

### 跨形态与几何统一

| # | 论文 | 开放记录（历史快照） | 详情 |
|---|------|----------------|------|
| 01 | RecMorph | **已开源** | [paper-recmorph](../entities/paper-recmorph.md) |
| 06 | InterMASH | **待发布** | [paper-intermash](../entities/paper-intermash.md) |

### 主动感知与实时控制

| # | 论文 | 开放记录（历史快照） | 详情 |
|---|------|----------------|------|
| 02 | ActiveScale | **代码/权重已发布；任务数据目录可获取（2026-10-10 重查）** | [paper-activescale](../entities/paper-activescale.md) |
| 03 | Real-Time EXPO-FT | **初收录待发布；后续入口见详情页** | [paper-real-time-expo-ft](../entities/paper-real-time-expo-ft.md) |
| 04 | FIERCE | **部分开源**（仓库仅 README，v1 全文已核对） | [paper-fierce](../entities/paper-fierce.md) |

### 物理可信数据与仿真资产

| # | 论文 | 开放记录（历史快照） | 详情 |
|---|------|----------------|------|
| 05 | DeformSmith | **待发布** | [paper-deformsmith](../entities/paper-deformsmith.md) |
| 08 | StrucPhysVideo | **已开源** | [paper-strucphysvideo](../entities/paper-strucphysvideo.md) |
| 09 | FPSA R2S2R | **待发布** | [paper-fpsa-r2s2r](../entities/paper-fpsa-r2s2r.md) |

### 落地与 agent 工程

| # | 论文 | 开放记录（历史快照） | 详情 |
|---|------|----------------|------|
| 07 | WetRobo | **已开源** | [paper-wetrobo](../entities/paper-wetrobo.md) |

## 综合观察（策展）

- **RecMorph + InterMASH** 代表两种跨 embodiment 接口：控制拓扑 vs 抓取几何 token。
- **ActiveScale + EXPO-FT** 分别补「视角–动作协同」与「推理延迟–控制闭环」。
- **DeformSmith + FPSA + StrucPhysVideo** 共用「物理约束写进数据/生成」主题，但对象不同（软体资产 / 刚性接口 / 视频 dynamics）。
- **WetRobo** 放在系统工程组，讨论接口与复现范围，不与运动控制训练成绩横向排名。

## 工程实践：用两篇原文做选型

| 遇到的瓶颈 | 先看 | 复现时先固定什么 |
|---|---|---|
| 相同任务换四足本体，观测和动作维度不同 | [RecMorph §III–V](https://arxiv.org/html/2609.18359v1) | 先固定速度指令、低层增益接口和地面条件；分别报告速度 RMSE、倾角、进度、跌倒率，再测真实机体。 |
| 遮挡导致操作看不到关键状态，固定相机不够 | [ActiveScale §III–IV](https://arxiv.org/html/2609.18514v2) | 区分相机输入与相机动作，在同一任务与数据预算下分别比较历史、位姿监督和人机中训，不只看整任务 SR。 |
| 动作块切换时出现执行空窗 | [Real-Time EXPO-FT](../entities/paper-real-time-expo-ft.md) | 单独记推理延迟、动作生成吞吐和低层执行频率；把延迟版本与硬件配置写入评测记录。 |

**原文核对示例。** RecMorph 的标称摩擦四平台仿真中，速度 RMSE 相对专用 MLP 由 0.276 降至 0.156 m/s；低摩擦跌倒率反而更高，不能把 Go1/Go2 的 40 次不跌倒外推为任意摩擦或任意本体。ActiveScale 五个真实操作类任务平均 SR 从 30% 到 70%；264.5 Hz 是生成动作吞吐，持续执行频率为 30 Hz，移动底座视频是遥操作展示。

## 局限

- 原盘点用于确定九篇范围，开放表是历史记录；不等于今天仍有相同权限或资产。按各原论文、官方仓和许可证分别查训练代码、权重、数据及部署文件。
- 共享控制的速度误差、主动感知的任务成功率及物理资产的可靠性不是一张榜。图中各组是阅读视角，不表示可以不经验证直接集成为一个系统。
- 原文锚点只支撑上面的两篇对照，不宣称此次复现、逐篇通读整套论文或完整读取公众号。

## 关联页面

- [VLA](../methods/vla.md)
- [cross-embodiment-transfer-strategy](../queries/cross-embodiment-transfer-strategy.md)
- [sim2real](../concepts/sim2real.md)
- [vla-deploy-12-papers-technology-map](./vla-deploy-12-papers-technology-map.md)

## 参考来源

- [RecMorph v1 原文归档](../../sources/papers/recmorph_arxiv_2609_18359.md) · [ActiveScale v2 原文归档](../../sources/papers/activescale_arxiv_2609_18514.md)

- [wechat_embodied_station_9_papers_perception_action_transfer_2026-09-17.md](../../sources/blogs/wechat_embodied_station_9_papers_perception_action_transfer_2026-09-17.md)

## 推荐继续阅读

- [具身智能小站原文](https://mp.weixin.qq.com/s/w6w1FzL2FG7vlFa27UYE6w)
