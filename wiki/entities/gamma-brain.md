---
type: entity
project_id: gamma-brain
project: https://github.com/Bench2Dex/Bench2Dex-Leaderboard/pull/22
tags: [wam, dexterous-manipulation, benchmark, gamma-robotics, teleai]
status: draft
updated: 2027-01-01
summary: "Gamma Robotics/TeleAI 的视觉多任务 WAM，在 Bench2Dex 单共享 checkpoint 26任务四通道5200回合团队提交获63.92% SR；白辰甲主页已公开圣诞包装视频；5B/JEPA/20Hz仍待技术报告确认。"
sources:
  - ../../sources/sites/gamma-brain-bench2dex.md
  - ../../sources/videos/gamma-brain-christmas-demo.md
original:
  - ../../sources/sites/gamma-brain-bench2dex.md
  - ../../sources/videos/gamma-brain-christmas-demo.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/bimanual-manipulation.md
  - gamma-robotics.md
  - paper-bench2dex.md
  - paper-gamma-zero.md
---

# Gamma-Brain：伽马智能 × TeleAI 世界动作模型（公开评测与作者演示）

## 一句话定义

Gamma-Brain 是团队已经提交 Bench2Dex 完整评测的多任务视觉世界动作模型；作者主页另展示双手协作圣诞礼物包装，技术报告与权重仍待公开。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 世界动作预测模型 |
| JEPA | Joint Embedding Predictive Architecture | 潜空间预测架构，转发线索未确认 |
| SR | Success Rate | 严格任务成功率 |
| LSCR | Long-horizon Subtask Completion Rate | 基准子任务完成评分 |

## 为什么重要

团队于2026-12-20向公开仿真灵巧手基准提交一套共享多任务策略，覆盖完整26任务与四种扰动通道，提供明确数据分母和协议，与单任务策略曲线不同。可追踪世界动作模型在不同手型的任务能力；不表示已经在全部机器人硬件上验证。

| 核心信息 | 内容 |
|---|---|
| 机构 | 伽马智能（Gamma Robotics）、中国电信人工智能研究院（TeleAI） |
| 一手来源 | [Bench2Dex 团队原始 PR #22](https://github.com/Bench2Dex/Bench2Dex-Leaderboard/pull/22) 与[提交说明](https://github.com/Bench2Dex/Bench2Dex-Leaderboard/blob/a471219/leaderboard/Gamma-Brain/README.md) |
| 官方演示 | [白辰甲主页](https://baichenjia.cn/) · [54.8 秒原始视频](https://baichenjia.cn/assets/projects/gamma-brain.mp4) |
| 输入 | 头部双目左路 RGB + 左右腕 RGB、关节本体、任务指令；无触觉 |
| 权重 | 单共享多任务 checkpoint，未公开模型版本及权重 |

## 核心原理

只能确认公开评测接口和策略类型，下图是提交文件描述的评测流程，不是还未公开的模型内部网络。

```mermaid
flowchart TD
    O["头部左RGB与左右腕RGB"] --> P["共享 Gamma-Brain WAM"]
    S["关节状态及任务指令"] --> P
    P --> E["Bench2Dex 官方模拟器 reach_and_stop"]
    E --> O
    E --> L["各任务通道记录及结果 JSON"]
    L --> M["SR、LSCR、效率与综合评分"]
```

转发线索提到 5B、在 JEPA 表征空间预测未来并利用第一视角视频灵巧手先验、声称全程20Hz、双臂包装场景。已找到作者公开演示，但未见正式技术报告，视频画面及字幕不提供这些技术细节，故不写成已确认的结构、训练数据或真实闭环频率。

## 工程实践与源码

截至2027-01-01，团队提交明确 code/weights N/A，JSON相应字段为空。官方组织未见该模型实现；源码运行时序图不适用。逐回合文件的 HF 提交24元数据已证实合并，但本次没有读取全部日志，仅核查完整聚合 JSON 及说明。

## 实验与评测

提交基准 revision 3daaca9，26任务×4通道×50回合，按均等任务汇总；同一多任务 checkpoint、vision-only。

| 通道 | 成功/总数 | 成功率 |
|---|---:|---:|
| None | 857/1300 | 65.92% |
| Equi. | 760/1300 | 58.46% |
| Inv. | 831/1300 | 63.92% |
| Full | 876/1300 | 67.38% |
| Overall | 3324/5200 | 63.92% |

LSCR80.87%，Efficiency0.9684，Score74.84（0.45×SR+0.45×LSCR+10×Efficiency）。效率字段不是 Hz；结果来自团队自报仿真提交、评测组织合并，未独立重跑。模型架构、真机成功率与20Hz测量起止皆未核实。

### 作者演示：圣诞礼物包装

白辰甲主页发布的 54.8 秒视频，展示拾取苹果、双手整理礼盒/合盖、将盒体置入礼袋、提起礼袋。末尾标明 Gamma-Brain 与两家机构，仍提示 Coming soon。画面有剪辑与多视角切换，不是无剪辑单回合日志；没有可核验的成功率、干预记录、策略频率或参数量。视频编码 30 fps 与机器人策略更新频率无关。详见[视频时间线及核对范围](../../sources/videos/gamma-brain-christmas-demo.md)。

## 结论

- 可确认团队已在 Bench2Dex 提交完整多任务评测和聚合结果。
- 作者发布的剪辑视频确认双手礼物包装存在演示；不证明完整无干预 rollout。
- 不能由榜单数据推导真实机器人频率、真机成功率或5B参数量。
- 技术报告和策略权重发布后，再补训练流程和源码运行图，当前保持草稿。

## 局限与风险

尚未获得模型自身原始技术报告、无剪辑真机试验记录或模型实现，未推断缺失信息；排行榜排名会变动，比较需固定协议和日期。已读团队基准提交、核对作者公开视频全时段抽帧（音轨未核听），不是尚未发布的模型报告。

## 关联页面

- [伽马智能](gamma-robotics.md)
- [Bench2Dex](paper-bench2dex.md)
- [Gamma-Zero](paper-gamma-zero.md)：同团队另一个有正式报告的全身 WAM，不应混同。
- [WAM 纵深 Stage 5](../../roadmap/depth-wam.md)：区分仿真汇总指标、视频演示与实际控制日志。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：解读同一共享策略在各仿真通道的任务成功率，并为真机单设验收。
- [生成式世界模型](../methods/generative-world-models.md)、[双臂操作](../tasks/bimanual-manipulation.md)

## 推荐继续阅读

- [Bench2Dex 官方榜单](https://bench2dex.github.io/Bench2Dex-Leaderboard/)
- [团队原始提交](https://github.com/Bench2Dex/Bench2Dex-Leaderboard/pull/22)

## 参考来源

- [团队官方评测提交归档](../../sources/sites/gamma-brain-bench2dex.md)
- [作者公开视频核对归档](../../sources/videos/gamma-brain-christmas-demo.md)
