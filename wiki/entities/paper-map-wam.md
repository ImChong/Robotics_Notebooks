---
type: entity
tags: [paper, world-model, memory, long-horizon]
status: complete
updated: 2027-01-02
arxiv: "2609.11561"
code: https://github.com/aipixel/MaP-WAM
related:
  - ../methods/vla.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../overview/dexterous-wm-humanoid-14-papers-technology-map.md
original: ../../sources/papers/map-wam_arxiv_2609_11561.md
sources:
  - ../../sources/papers/map-wam_arxiv_2609_11561.md
  - ../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md
summary: "多模态情景记忆转分段语言—视觉计划；RMBench 83.3%、真机 78.0%。"
authors:
  - "Sizhe Zhao"
  - "Haozhe Xie"
  - "Weiyu Zhao"
  - "Chenchu Zhang"
  - "Huan Wang"
  - "Chenyang Wang"
  - "Qinglin Liu"
  - "Shengping Zhang"
---

# MaP-WAM（arXiv:2609.11561）

**MaP-WAM**（[Memory as Plans: World-Action Modeling with Memory-Grounded Planning](https://arxiv.org/abs/2609.11561)）来自 [具身智能小站 14 篇盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)。多模态情景记忆转分段语言—视觉计划；RMBench 83.3%、真机 78.0%。

> 署名核对（2027-01-02）：[arXiv:2609.11561v1 作者元数据](https://arxiv.org/abs/2609.11561v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**长任务记忆不必每步塞进执行器——把情景记忆编译成分段计划再按需切换。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| WM | World Model | 预测未来观测或表征的动力学模型 |
| IL | Imitation Learning | 模仿学习 |
| RL | Reinforcement Learning | 强化学习 |
| DoF | Degrees of Freedom | 自由度 |

## 为什么重要

- 纳入本期 **灵巧手 / 世界模型 / 人形控制 / VLA** 主线之一。
- 开源状态：**已开源**（步骤 2.5 核查，2026-09-11）。
- 与 [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md) 中同类工作可横向对照。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.11561](https://arxiv.org/abs/2609.11561) |
| **项目页** | https://sizhezhao.github.io/projects/MaP-WAM/ |
| **代码/资源** | https://github.com/aipixel/MaP-WAM |
| **开源** | **已开源** |
| **文内指标** | RMBench 83.3%；真机任务 78.0%。 |


## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 用户/脚本
  participant R as 官方仓库入口
  participant M as 模型/规划器
  participant E as 仿真或真机环境
  U->>R: clone + 安装依赖
  U->>M: 加载配置/权重
  U->>E: rollout / 规划 / 控制
  M-->>E: 动作或轨迹
  E-->>U: 成功率/指标日志
```


## 实验与评测

RMBench 表 1 的九任务平均 83.3%，LingBot-VA 77.1%；Rearrange Blocks 单项却是 66% 对 100%。表 2 选三项任务单独消融，完整模型平均 96.7%，去进度条件 54.0%，不可用作全 RMBench 平均。

| 项 | 文内口径 |
|----|----------|
| 要点 | RMBench 83.3%；真机任务 78.0%。 |

- **读法：** 本页为清单摘要，上表取自 [公众号盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md) 与项目页；具体对照方法、任务集与逐项指标以 **原文 PDF** 为准（[参考来源](#参考来源)）。

## 与其他工作对比

- **把长程记忆整段喂给执行器的策略** — 上下文随任务长度膨胀、每步都要重读；MaP-WAM 把多模态情景记忆 **编译成分段语言—视觉计划**，执行期按需切换段落。
- **[UniMPA](./paper-unimpa.md)** — 同为「记忆 + 预测 + 动作」栈，但 UniMPA 把记忆绑到 **动作接地的转移建模**（进度流 / 转移关键像素）；MaP-WAM 走 **显式分段计划** 这一层抽象。
- **[WAM / 具身 ICL 家族横向对照](../comparisons/wam-ttt-robottt-stellavla-zero-wam-embodied-icl.md)** — 该页对照 WAM 系方法的上下文利用方式，可用来定位 MaP-WAM 的记忆—计划接口在家族中的位置。
- **[FARM](./paper-farm-failure-readout.md)** — 同样复用世界模型表征，但用途是 **运行时失败监控**；MaP-WAM 用于 **任务分解与计划切换**。
- **[Generative World Models](../methods/generative-world-models.md)** — 该页给出世界模型的通用分类；MaP-WAM 的文内口径为 RMBench 83.3%、真机任务 78.0%。

- **读法：** 以上为知识库内 **路线级** 对照；与原文 baseline 的逐项定量比较与消融以 **原文 PDF** 为准（[参考来源](#参考来源)）。

## 结论

**MaP-WAM 适合作为本期「已开源」边界下的快速索引页，部署前请核对仓库/README 可运行性。**

1. 核心贡献：长任务记忆不必每步塞进执行器——把情景记忆编译成分段计划再按需切换。
2. 开源结论：**已开源** — 以项目页实际链接为准（入库日 2026-09-11）。
3. 横向对照见 [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md)，避免与同 arXiv 重复造页。

## 工程实践

把历史段记忆交给高层视觉计划，短视野执行器消费当前进度与计划窗口。部署检查按失败段追踪校准漂移，并分别测规划刷新和 executing chunk 的耗时；不要用单一端到端数字混合两端。

## 局限与风险

依赖现有基准提供任务分段结构；非分段示范的自动识别尚未验证。计划—观测对齐用训练外的轻量校准，视觉复杂变化或遮挡可能使进度估计偏移。

## 关联页面

- [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)
- [Generative World Models](../methods/generative-world-models.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

- [map-wam_arxiv_2609_11561.md](../../sources/papers/map-wam_arxiv_2609_11561.md)
- [wechat 14篇盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)
- [arXiv:2609.11561](https://arxiv.org/abs/2609.11561)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.11561)
- [项目页/资源](https://sizhezhao.github.io/projects/MaP-WAM/)
- [代码/资源](https://github.com/aipixel/MaP-WAM)
