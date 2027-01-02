---
type: entity
project_id: mabel
tags:
  - paper
  - data-collection
  - cross-embodiment
status: complete
updated: 2027-01-02
arxiv: "2611.04083"
project: https://robotmabel.github.io/website/
code: https://github.com/robotmabel/open_mabel
related:
  - ../concepts/embodied-data-collection-four-layers-taxonomy.md
  - ../tasks/teleoperation.md
  - ../methods/imitation-learning.md
  - ../tasks/bimanual-manipulation.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
original: ../../sources/papers/final331-20261212-66.md
sources:
  - ../../sources/papers/final331-20261212-66.md
  - ../../sources/papers/mabel_arxiv_2611_04083.md
  - ../../sources/repos/mabel.md
  - ../../sources/sites/mabel.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "MABEL（arXiv:2611.04083）：将移动底盘、升降躯干、双臂和灵巧手接入统一控制接口，贯通遥操作采集与模仿学习；适合评估工作空间、集成成本与整机协同的团队。"
authors:
  - "Qilong Cheng"
  - "Rooholla Khorrambakht"
  - "Mohamed Yassine Kabouri"
  - "Quang Nam Nguyen"
  - "Luca Macesanu"
  - "Haoran Zhou"
  - "Yipeng Wang"
  - "Ludovic Righetti"
institutions: [utoronto, nyu]
---

# MABEL（arXiv:2611.04083）

**MABEL**（*MABEL: An Open Anthropomorphic Mobile Bimanual Platform for Teleoperation and Learning*，[arXiv:2611.04083](https://arxiv.org/abs/2611.04083)，[项目页](https://robotmabel.github.io/website/)，[代码](https://github.com/robotmabel/open_mabel)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「数据采集与跨形态迁移」组。

> 署名核对（2027-01-02）：[arXiv:2611.04083v1 作者元数据](https://arxiv.org/abs/2611.04083v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2611.04083v1 同版本原文署名区](https://arxiv.org/html/2611.04083v1)，核对论文标题；明确匹配的已注册机构：University of Toronto、New York University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

**将移动底盘、升降躯干、双臂和灵巧手接入统一控制接口，贯通遥操作采集与模仿学习；适合评估工作空间、集成成本与整机协同的团队。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MABEL | Mobile Anthropomorphic Bimanual Embodiment for Learning | 移动双臂机器人平台 |
| ACT | Action Chunking with Transformers | 模仿学习策略 |
| DOF | Degrees of Freedom | 自由度 |

## 为什么重要

- 把双臂灵巧操作扩展到移动平台。
- 开源结论：**已开源**（步骤 2.5，2026-11-04）。官方仓库已公开硬件、固件、仿真与学习代码；可复现程度尚待核验。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
  A[头部与手部跟踪] --> B[动作重定向]
  B --> C[统一命令接口与全身控制]
  C --> D[仿真或真实机器人]
  D --> E[遥操作示范数据]
  E --> F[模仿学习训练]
  F --> C
```

论文介绍的共用接口将示范采集和策略执行连接起来。上述图依据论文摘要及项目说明，本轮已核对固定版论文全文及公开仿真遥操作入口。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.04083](https://arxiv.org/abs/2611.04083) |
| **开源** | **已开源** |
| **要点** | 将移动底盘、升降躯干、双臂和灵巧手接入统一控制接口，贯通遥操作采集与模仿学习；适合评估工作空间、集成成本与整机协同的团队。 |
| **文内指标** | 论文摘要报告 56 个功能自由度、约 8100 美元零件成本，以及机器人热点下 137 ms 平均端到端视频延迟；更多视频链路条件见原文第 VI-C 节。 |

## 源码运行时序图

静态核对官方 `server/run.sh` 和 `server/start_teleop.sh`。下图只描述 MuJoCo 遥操作启动边界，不代表真机固件、训练或硬件调度路径。

```mermaid
sequenceDiagram
    actor U as 使用者
    participant R as run.sh
    participant T as start_teleop.sh
    participant C as sim_camera_server.py
    participant B as sim_teleop_bridge.py
    U->>R: 选择仿真场景并启动
    R->>T: 传入场景和遥操作选项
    T->>C: 后台启动摄像流服务
    T->>B: 启动遥操作桥
    B-->>C: 发布仿真状态供摄像流使用
```

## 实验与评测

- 各网络模式的视频延迟见下方原文边界核对。
- 零件成本的统计不应视同商用交付总成本。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 原文边界核对

论文分别报告机器人 Wi‑Fi 热点、LAN 及中继的视频玻璃到玻璃延迟约为 137、150 和 260 ms，链路包含拍摄、编码、传输、解码和显示。

这些是立体视频链路，不是控制指令到执行器的端到端延迟，也不证明远程拥塞下的尾延迟。源码只静态核对公开仿真遥操作入口，没有运行或验证硬件。

## 结论

**把双臂灵巧操作扩展到移动平台：将移动底盘、升降躯干、双臂和灵巧手接入统一控制接口，贯通遥操作采集与模仿学习；适合评估工作空间、集成成本与整机协同的团队。**

1. 开源边界：**已开源** — 官方仓库已公开硬件、固件、仿真与学习代码；可复现程度尚待核验。
2. 核心机制：将移动底盘、升降躯干、双臂和灵巧手接入统一控制接口，贯通遥操作采集与模仿学习；适合评估工作空间、集成成本与整机协同的团队。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [embodied-data-collection-four-layers-taxonomy](../concepts/embodied-data-collection-four-layers-taxonomy.md)
- [teleoperation](../tasks/teleoperation.md)
- [imitation-learning](../methods/imitation-learning.md)
- [bimanual-manipulation](../tasks/bimanual-manipulation.md)
- [teleoperation](../tasks/teleoperation.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)

## 参考来源

- [固定一手资料核对](../../sources/papers/final331-20261212-66.md)

- [mabel_arxiv_2611_04083.md](../../sources/papers/mabel_arxiv_2611_04083.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.04083](https://arxiv.org/abs/2611.04083)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.04083)
- [项目页](https://robotmabel.github.io/website/)
- [https://github.com/robotmabel/open_mabel](https://github.com/robotmabel/open_mabel)


## 局限与风险

这些是立体视频链路，不是控制指令到执行器的端到端延迟，也不证明远程拥塞下的尾延迟。源码只静态核对公开仿真遥操作入口，没有运行或验证硬件。


## 工程实践

这些是立体视频链路，不是控制指令到执行器的端到端延迟，也不证明远程拥塞下的尾延迟。源码只静态核对公开仿真遥操作入口，没有运行或验证硬件。
