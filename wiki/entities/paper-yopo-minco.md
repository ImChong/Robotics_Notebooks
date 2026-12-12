---
type: entity
tags: ['paper', 'uav', 'motion-planning', 'end-to-end', 'aerial-robotics']
status: complete
updated: 2026-09-15
arxiv: "2608.15741"
code: https://github.com/TJU-Aerial-Robotics/YOPO/tree/YOPO-MINCO
related:
  - ../tasks/locomotion.md
  - ../methods/smooth-navigation-path-generation.md
  - ../methods/imitation-learning.md
  - ../overview/vla-robustness-9-papers-technology-map.md
sources:
  - ../../sources/papers/yopo_minco_arxiv_2608_15741.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md
  - ../../sources/repos/yopo-minco.md
summary: "YOPO-MINCO（arXiv:2608.15741，TJU Aerial Robotics）：两段 MINCO、多同伦预测与 ranking loss 改造 YOPO；YOPO-MINCO 分支已开源。"
original:
  - ../../sources/papers/last500-20261212-rank-700.md
---

# YOPO-MINCO

**Some Modifications to Our End-to-End UAV Planner**（[arXiv:2608.15741](https://arxiv.org/abs/2608.15741)，[项目页](https://github.com/TJU-Aerial-Robotics/YOPO/tree/YOPO-MINCO)）——天津大学 Aerial Robotics。

## 一句话定义

**端到端规划仍需要把几何结构与优化约束显式放回系统。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| YOPO | You Only Plan Once | 学习式单阶段 UAV 规划器 |
| MINCO | Minimum Control | 最小控制轨迹参数化 |
| ESDF | Euclidean Signed Distance Field | 可微距离场代价 |

## 关联页面

[机器人操作](../tasks/manipulation.md)：对照具身策略输入、动作执行和任务指标。

## 核心原理

YOPO-MINCO 以深度图直接给轨迹候选，并把后续轨迹连续性约束与单次前向感知分开分析。

## 工程实践

这里只记录民用避障研究与实验口径，不由场内移动结果推断其它设备、动态障碍或安全域可用性。

## 局限与风险

这里只记录民用避障研究与实验口径，不由场内移动结果推断其它设备、动态障碍或安全域可用性。

## 为什么重要

- 纳入 [具身智能小站 2026-08-23 九篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md) 的「长视野 VLA → 动作分布 → 真实交互」主线。
- 开源状态（入库日）：**已开源**。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 天津大学 Aerial Robotics |
| **出处** | arXiv:2608.15741（2026-08） |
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
| **主结果** | 更丰富轨迹表示、更安全避障与更直接路径；保留 YOPO 可微代价反传训练范式。 |

- 数据出处：[ingest 摘录](../../sources/papers/yopo_minco_arxiv_2608_15741.md)。

## 结论

**软约束优化的局部极小可通过 MINCO 分段、多同伦候选与排序损失缓解。**

- two-piece MINCO 以时间换平滑
- 多 homotopy class 候选扩展表达能力
- barrier penalty 与曲率限速提升安全性
- ranking loss 替代分数回归
- YOPO-MINCO 分支含训练/部署脚本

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

## 与其他页面的关系

- [locomotion](../tasks/locomotion.md)
- [smooth-navigation-path-generation](../methods/smooth-navigation-path-generation.md)
- [imitation-learning](../methods/imitation-learning.md)
- [vla-robustness-9-papers-technology-map](../overview/vla-robustness-9-papers-technology-map.md)

## 参考来源

- [yopo_minco_arxiv_2608_15741](../../sources/papers/yopo_minco_arxiv_2608_15741.md)
- [yopo-minco](../../sources/repos/yopo-minco.md)
- [wechat_embodied_station_9_papers_open_source_2026-08-23](../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md)

## 推荐继续阅读

- [arXiv:2608.15741](https://arxiv.org/abs/2608.15741)
- [官方代码](https://github.com/TJU-Aerial-Robotics/YOPO/tree/YOPO-MINCO)


## 一手证据核对：正文、轨迹约束与物理评测；全文 v1

YOPO-MINCO 以深度图直接给轨迹候选，并把后续轨迹连续性约束与单次前向感知分开分析。

这里只记录民用避障研究与实验口径，不由场内移动结果推断其它设备、动态障碍或安全域可用性。

- [原文核对归档](../../sources/papers/last500-20261212-rank-700.md)。
