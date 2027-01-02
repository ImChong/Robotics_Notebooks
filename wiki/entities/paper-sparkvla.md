---
type: entity
tags: ['paper', 'vla', 'action-chunking', 'manipulation', 'long-horizon']
status: complete
updated: 2027-01-02
arxiv: "2608.16172"
code: https://github.com/huhuhushou/SparkVLA
related:
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
  - ../overview/vla-robustness-9-papers-technology-map.md
original: ../../sources/papers/health-next200-129-sparkvla.md
sources:
  - ../../sources/papers/health-next200-129-sparkvla.md
  - ../../sources/papers/sparkvla_arxiv_2608_16172.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-17_part1.md
  - ../../sources/sites/sparkvla.md
  - ../../sources/repos/sparkvla.md
summary: "SparkVLA（arXiv:2608.16172）：层级 VLA 将 Stop 与 action-prefix 统一排序；RoboCerebra 47.12%；GitHub 已开源。"
authors:
  - "Xunyao Lei"
  - "Renjun Wu"
  - "Tianlin Huo"
  - "Xuesong Li"
---

# SparkVLA

**SparkVLA: Stop-Aware Hierarchical VLA with Adaptive Action Chunking for Long-Horizon Manipulation**（[arXiv:2608.16172](https://arxiv.org/abs/2608.16172)，[项目页](https://icr-lab.github.io/SparkVLA)）——（见论文作者列表；项目页标注 Anonymous Authors）。

> 署名核对（2027-01-02）：[arXiv:2608.16172v1 作者元数据](https://arxiv.org/abs/2608.16172v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**停机判断与 action chunk 长度必须在同一接口上联合决策，而不是拆成两个阈值问题。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作大模型 |
| AC | Action Chunking | 动作分块执行 |
| HPE | Hierarchical Planning Executor | 层级规划执行基线对照 |

## 为什么重要

- 纳入 [具身智能小站 2026-08-23 九篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md) 的「长视野 VLA → 动作分布 → 真实交互」主线。
- 开源状态（入库日）：**已开源**。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | （见论文作者列表；项目页标注 Anonymous Authors） |
| **出处** | arXiv:2608.16172（2026-08） |
| **开源** | **已开源** |

### 流程总览

```mermaid
flowchart LR
  obs[观测/指令] --> core[核心方法模块]
  core --> act[动作/规划输出]
  act --> rob[仿真或真机闭环]
```

## 评测

| 项 | 内容 |
|----|------|
| **主结果** | RoboCerebra 平均成功率 **47.12%**（官方层级 baseline 30.57%）；三任务真机平均 **69.3%**。 |

- 数据出处：[ingest 摘录](../../sources/papers/sparkvla_arxiv_2608_16172.md)。

## 对比

同一 RoboCerebra 评测中，SPARK-VLA 的 47.12% 可与层级执行对照 30.57% 比较。三项真机平均属于另一实验设置，不能与前述模拟基准直接相减。

## 结论

**长视野层级 VLA 的接口决策应把 Stop 与所有 action-prefix 放进同一排序问题。**

- Stop 与 prefix 统一候选集排序，减少阈值调参
- Anchor-Conditioned Context Encoding 缓存子任务锚点
- RoboCerebra 显著超过官方层级 baseline
- 真机多步任务验证收益
- 官方 GitHub 已链

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant Repo as 官方仓库
    participant Train as 训练/规划入口
    participant Eval as 评测/部署
    Dev->>Repo: clone 与环境配置
    Dev->>Train: 按 README 运行训练或规划
    Train-->>Dev: checkpoint / 轨迹输出
    Dev->>Eval: 仿真或真机评测
    Eval-->>Dev: 成功率/延迟指标
```

## 关联页面

- [vla](../methods/vla.md)
- [action-chunking](../methods/action-chunking.md)
- [manipulation](../tasks/manipulation.md)
- [vla-robustness-9-papers-technology-map](../overview/vla-robustness-9-papers-technology-map.md)

## 参考来源

- [固定版本原文核对](../../sources/papers/health-next200-129-sparkvla.md)

- [sparkvla_arxiv_2608_16172](../../sources/papers/sparkvla_arxiv_2608_16172.md)
- [sparkvla](../../sources/sites/sparkvla.md)
- [sparkvla](../../sources/repos/sparkvla.md)
- [wechat_embodied_station_9_papers_open_source_2026-08-23](../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md)

## 推荐继续阅读

- [arXiv:2608.16172](https://arxiv.org/abs/2608.16172)
- [官方代码](https://github.com/huhuhushou/SparkVLA)

## 核心原理

由停止感知的高层决策和可调整动作块的低层策略组成长程 VLA。

## 工程实践

对照固定和自适应动作块时同时统计暂停决策、后续重新规划、实际执行步数。

## 局限与风险

微平均受各条件试验数影响，不表示在任意真实长程操作任务上同等提升。

## 原文核对：评测口径

表 1 RoboCerebra 汇总成功率 47.12%，是所列全部条件的微平均；Dynamic、Memory 和 Mix 等分组应分开解释。

微平均受各条件试验数影响，不表示在任意真实长程操作任务上同等提升。
