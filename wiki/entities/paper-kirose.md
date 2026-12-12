---
type: entity
project_id: kirose
tags:
  - paper
  - data-collection
  - demonstration
status: complete
updated: 2026-12-12
arxiv: "2610.31801"
project: https://berkeleyautomation.github.io/kirose/
related:
  - ../concepts/embodied-data-collection-four-layers-taxonomy.md
  - ../methods/imitation-learning.md
  - ../tasks/teleoperation.md
  - ../overview/embodied-station-2026-10-29-58-papers-technology-map.md
sources:
  - ../../sources/papers/health-next500-372-kirose.md
  - ../../sources/papers/kirose_arxiv_2610_31801.md
  - ../../sources/sites/kirose.md
  - ../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md
summary: "KiRoSe（arXiv:2610.31801）：KiRoSe将重复运动模式编码为稀疏词元，再交给语言模型识别子任务；跨机器人与人类动作实验展示迁移潜力，也让进度分析不必总读多路视频。"
original: ../../sources/papers/health-next500-372-kirose.md
---

# KiRoSe（arXiv:2610.31801）

**KiRoSe**（*KiRoSe: Using Kinematic Data for Efficient Segmentation of Robot Demonstrations*，[arXiv:2610.31801](https://arxiv.org/abs/2610.31801)，[项目页](https://berkeleyautomation.github.io/kirose/)）来自 [具身智能小站 2026-10-29 盘点](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)，属「示范数据与数据引擎」组。

## 一句话定义

**KiRoSe将重复运动模式编码为稀疏词元，再交给语言模型识别子任务；跨机器人与人类动作实验展示迁移潜力，也让进度分析不必总读多路视频。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| KiRoSe | KiRoSe: Using Kinematic Data for Efficient Segmentation of Robot Demonstrations | 本文方法 / 基准的简称 |

## 为什么重要

- 用运动学词元压缩示范分段成本。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-10-29）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样（脚本扫描）。
- 同期同组工作见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
  subgraph S1["阶段一：转移监督的稀疏运动词表（§3.2）"]
    X["运动学流 X：双臂末端线速度、角速度、夹爪开合率（14 维，§4.1）"] --> ENC["时间编码器 fφ：残差时间卷积，得到逐步特征 H"]
    ANN["转移标注 (τi, yi-, yi+)，转成软边界目标 st"] --> LOSS["辅助边界预测头 bψ + focal BCE 损失<br/>训练后丢弃 bψ"]
    ENC --> LOSS
    ENC --> POOL["冻结 fφ，均匀网格时间池化"]
    POOL --> VQ["最近邻量化到 K-means 码本（K = 512）"]
    VQ --> SMT["离散运动词元序列 Z = SMT"]
  end
  subgraph S2["阶段二：语言模型读取（§3.3）"]
    INS["任务指令"] --> PR["提示 P：指令 + 运动词元 + 每秒时间标记"]
    SMT --> PR
    PR --> LM["预训练语言模型，新增 512 个运动词元嵌入<br/>（实验中为 LoRA 适配的 Qwen3.5-9B）"]
    LM --> JS["JSON 输出：每段起止时间 + 自然语言动作描述"]
  end
```

图依据：论文 §3 / Fig.2 的文字描述（§3.1–§3.3）与 §4.1；Fig.2 图本身未能从文本提取，读取器型号 Qwen3.5-9B 来自 Table 2 图注。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.31801](https://arxiv.org/abs/2610.31801) |
| **开源** | **项目页未列 GitHub** |
| **要点** | KiRoSe将重复运动模式编码为稀疏词元，再交给语言模型识别子任务；跨机器人与人类动作实验展示迁移潜力，也让进度分析不必总读多路视频。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样（脚本扫描）。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**用运动学词元压缩示范分段成本：KiRoSe将重复运动模式编码为稀疏词元，再交给语言模型识别子任务；跨机器人与人类动作实验展示迁移潜力，也让进度分析不必总读多路视频。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样（脚本扫描）。
2. 核心机制：KiRoSe将重复运动模式编码为稀疏词元，再交给语言模型识别子任务；跨机器人与人类动作实验展示迁移潜力，也让进度分析不必总读多路视频。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

按任务而非按单帧划分验证集；分别评估边界时序和标签正确性。

## 局限与风险

分段证据针对设定的标注粒度和任务；附录说明时间插值仍限制相邻动作的边界判断。

## 一手资料复核

表 2 的动作语义分段覆盖 200 条 YAM 示范、来自 10 项留出任务；表 3 另列 Ego-Exo4D 中未见任务的词汇。

分段证据针对设定的标注粒度和任务；附录说明时间插值仍限制相邻动作的边界判断。

## 关联页面

- [embodied-data-collection-four-layers-taxonomy](../concepts/embodied-data-collection-four-layers-taxonomy.md)
- [imitation-learning](../methods/imitation-learning.md)
- [teleoperation](../tasks/teleoperation.md)
- [embodied-station-2026-10-29-58-papers-technology-map](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-next500-372-kirose.md)

- [kirose_arxiv_2610_31801.md](../../sources/papers/kirose_arxiv_2610_31801.md)
- [wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)
- [arXiv:2610.31801](https://arxiv.org/abs/2610.31801)
- [arXiv PDF](https://arxiv.org/pdf/2610.31801)：已通读方法部分（实验与附录以略读为准）：§3 KiRoSe Pipeline（§3.1 至 §3.3）、§4.1 实现与协议、§4 其余实验略读

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.31801)
- [项目页](https://berkeleyautomation.github.io/kirose/)
