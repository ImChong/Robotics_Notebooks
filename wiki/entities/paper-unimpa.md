---
type: entity
tags: [paper, world-model, manipulation, memory]
status: complete
updated: 2027-01-02
arxiv: "2609.11875"
code: https://github.com/JiuTian-VL/UniMPA
related:
  - ../methods/vla.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../overview/dexterous-wm-humanoid-14-papers-technology-map.md
sources:
  - ../../sources/papers/inbound200-20261212-289-paper-unimpa.md
  - ../../sources/papers/unimpa_arxiv_2609_11875.md
  - ../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md
summary: "进度流 + 转移关键像素 + 视觉—动作记忆库统一记忆-预测-动作；LIBERO/RoboTwin 2.0/VLABench/双臂真机评测。"
original: ../../sources/papers/inbound200-20261212-289-paper-unimpa.md
authors:
  - "Wei Li"
  - "Rui Shao"
  - "Jie He"
  - "Lingsen Zhang"
  - "Ziwei Liu"
  - "Liqiang Nie"
---

# UniMPA（arXiv:2609.11875）

**UniMPA**（[UniMPA: A Unified Memory-Prediction-Action Model via Action-Grounded Transition Modeling](https://arxiv.org/abs/2609.11875)）来自 [具身智能小站 14 篇盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)。进度流 + 转移关键像素 + 视觉—动作记忆库统一记忆-预测-动作；LIBERO/RoboTwin 2.0/VLABench/双臂真机评测。

> 署名核对（2027-01-02）：[arXiv:2609.11875v1 作者元数据](https://arxiv.org/abs/2609.11875v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**用动作接地的转移建模，把未来预测与可执行动作原型绑定在同一记忆-预测-动作栈。**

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
| **arXiv** | [2609.11875](https://arxiv.org/abs/2609.11875) |
| **项目页** | https://jiutian-vl.github.io/UniMPA-page/ |
| **代码/资源** | https://github.com/JiuTian-VL/UniMPA |
| **开源** | **已开源** |
| **文内指标** | LIBERO、RoboTwin 2.0、VLABench 与双臂真机套件评测。 |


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

| 项 | 文内口径 |
|----|----------|
| 要点 | LIBERO、RoboTwin 2.0、VLABench 与双臂真机套件评测。 |

- **读法：** 本页为清单摘要，上表取自 [公众号盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md) 与项目页；具体对照方法、任务集与逐项指标以 **原文 PDF** 为准（[参考来源](#参考来源)）。

## 与其他工作对比

- **纯视频预测式世界模型** — 预测未来帧但与可执行动作脱钩；UniMPA 用 **动作接地的转移建模**（进度流 + 转移关键像素）把预测绑到动作原型上。
- **[MaP-WAM](./paper-map-wam.md)** — 同属记忆-预测-动作栈，但 MaP-WAM 先把记忆编译成 **分段计划** 再执行；UniMPA 把记忆库、预测与动作放进 **同一栈** 内联查询。
- **[Action Chunking](../methods/action-chunking.md)** — 靠固定长度动作块缓解长程一致性；UniMPA 用 **视觉—动作记忆库** 检索动作原型，长度不固定。
- **[FARM](./paper-farm-failure-readout.md)** — 复用世界模型表征做 **失败监控**；UniMPA 复用它做 **动作生成**，是同一表征的两种下游。
- **[Generative World Models](../methods/generative-world-models.md)** — 该页给出世界模型的通用分类；UniMPA 的文内评测覆盖 LIBERO、RoboTwin 2.0、VLABench 与双臂真机套件。

- **读法：** 以上为知识库内 **路线级** 对照；与原文 baseline 的逐项定量比较与消融以 **原文 PDF** 为准（[参考来源](#参考来源)）。

## 结论

**UniMPA 适合作为本期「已开源」边界下的快速索引页，部署前请核对仓库/README 可运行性。**

1. 核心贡献：用动作接地的转移建模，把未来预测与可执行动作原型绑定在同一记忆-预测-动作栈。
2. 开源结论：**已开源** — 以项目页实际链接为准（入库日 2026-09-11）。
3. 横向对照见 [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md)，避免与同 arXiv 重复造页。

## 工程实践

附录 G 的异步记忆只在完整 rollout 结束后入库，追加的视觉—动作和动作—视觉条目供下一个 rollout 使用。

## 局限与风险

未做到当前执行中在线追加和使用这次经验；固定未来偏移和动作时域也可能无法兼顾快速接触变化和慢的自由运动。

## 关联页面

- [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)
- [Generative World Models](../methods/generative-world-models.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

- [原文核对摘要](../../sources/papers/inbound200-20261212-289-paper-unimpa.md)：附录 G 的异步记忆只在完整 rollout 结束后入库，追加的视觉—动作和动作—视觉条目供下一个 rollout 使用。未做到当前执行中在线追加和使用这次经验；固定未来偏移和动作时域也可能无法兼顾快速接触变化和慢的自由运动。

- [unimpa_arxiv_2609_11875.md](../../sources/papers/unimpa_arxiv_2609_11875.md)
- [wechat 14篇盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)
- [arXiv:2609.11875](https://arxiv.org/abs/2609.11875)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.11875)
- [项目页/资源](https://jiutian-vl.github.io/UniMPA-page/)
- [代码/资源](https://github.com/JiuTian-VL/UniMPA)
