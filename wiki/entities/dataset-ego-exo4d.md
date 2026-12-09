---
type: entity
tags:
  - dataset
  - egocentric
  - exocentric
  - human-video
status: complete
updated: 2026-12-09
summary: "第一与第三视角同步的技能活动视频：1,286 小时、740 名参与者、13 座城市。"
related:
  - ./paper-ego4d.md
  - ../overview/embodied-dataset-panorama-2026-10.md
  - ../comparisons/humannet-table1-human-video-corpora.md
  - ../methods/vla.md
  - ../concepts/embodied-scaling-laws.md
sources:
  - ../../sources/datasets/ego-exo4d-official.md
  - ../../sources/datasets/wechat-embodied-dataset-panorama-2026-10-19.md
original:
  - ../../sources/datasets/ego-exo4d-official.md
---

# Ego-Exo4D

## 一句话定义

**Ego-Exo4D**：同步采集第一视角与多台第三视角视频的技能型活动数据集。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric | 第一人称视角 |
| Exo | Exocentric | 第三人称视角 |
| IMU | Inertial Measurement Unit | 惯性测量单元 |

## 数据集速查

| 维度 | 速查 |
|------|------|
| 机构 | Meta + 多所高校 |
| 时间 | 2023-11（CVPR 2024） |
| 许可证 | 数据及标注需接受 [Ego-Exo4D 专用协议](https://docs.ego-exo4d-data.org/getting-started/)，不等于工具仓许可 |
| 重定向就绪度 | 未评估：需按目标机器人形态核对动作与观测空间 |
| 规模 | 1,286 小时为 Ego 与 Exo 视频合计；5,035 个 take；740 名参与者、13 座城市、123 个场景 |
| 模态 | 多声道音频、眼动、三维点云、相机位姿、IMU |
| 标注 | 教练点评、参与者讲解、原子动作描述三类语言标注 |

## 为什么重要

- 同时提供第一视角与外部视角，适合研究人类技能在两种视角下的对应关系。

## 核心原理

同一活动同步多机位与佩戴式设备采集，并配套多项理解与估计基准。

### 数据流水线

```mermaid
flowchart LR
  CAP["740 名参与者 / 123 种自然场景同步采集 (佩戴式第一视角 + 多台第三视角机位, 1,286 小时)"] --> MOD["多模态数据 (Ego/Exo 视频 + 多声道音频 + 眼动 + 三维点云 + 相机位姿 + IMU)"]
  MOD --> ANNO["三类语言标注 (教练点评 / 参与者讲解 / 原子动作描述)"]
  ANNO --> BENCH["第一视角与外部视角对应关系、理解与估计基准"]
```

## 工程实践

| 项 | 说明 |
|----|------|
| 获取 | 先签协议，再使用官方 egoexo 下载工具；优先下载 metadata 与所需 split/parts，按同一 take 及同步时间轴配对视角 |

## 源码运行时序图

源码只核对到 [官方入口 ego4d/egoexo/download/cli.py](https://github.com/facebookresearch/Ego4d/blob/main/ego4d/egoexo/download/cli.py) 与公开下载说明，不绘制模型训练或未复核的下载器内部实现。

```mermaid
sequenceDiagram
    participant User as 已许可的使用者
    participant Entry as egoexo download cli.py
    participant Shared as ego4d.internal.download.cli
    User->>Entry: 指定版本、parts 及所需 views / splits
    Entry->>Shared: create_arg_parse 使用 egoexo 与默认 v2
    Shared-->>Entry: 参数解析器
    Entry->>Entry: parse_args
    Entry->>Shared: download_main(args)
```

## 局限与风险

- 以视频理解为主，对机器人动作的直接可用性较弱（推测）。
- 数据按理解、估计与技能分析任务组织，不能假定每个 take 都具备手部、身体、物体等全部标注，也不包含目标机器人的关节控制量。

## 关联页面

- [Ego4D](paper-ego4d.md)：较早的日常第一视角语料和五类基准，不是 Ego-Exo4D 的下载版本。

- [具身数据集全景（85 项去重映射）](../overview/embodied-dataset-panorama-2026-10.md)
- [humannet-table1-human-video-corpora](../comparisons/humannet-table1-human-video-corpora.md)
- [vla](../methods/vla.md)
- [embodied-scaling-laws](../concepts/embodied-scaling-laws.md)

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：对照相关方法与适用场景。

## 参考来源

- [论文 v4、官方数据文档与许可核对](../../sources/datasets/ego-exo4d-official.md)

- [2026-10-19 公众号综述：全球 85 个具身智能数据集全景](../../sources/datasets/wechat-embodied-dataset-panorama-2026-10-19.md)

## 推荐继续阅读

- [官方数据页](https://ego-exo4d-data.org/)
