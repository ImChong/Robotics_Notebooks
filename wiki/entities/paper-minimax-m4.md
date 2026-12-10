---
type: entity
project_id: minimax-m4
tags: [paper, minimax, multimodal, moe, sparse-attention, inference, distillation]
status: complete
updated: 2026-12-10
venue: "MiniMax Technical Report"
project: "https://www.minimax.io/blog/m4"
summary: "MiniMax-M4 用双分支稀疏注意力和 SSD KV 缓存缓解设备内存压力，并用多教师在策略蒸馏把 28 个强化学习专长合入单模型。"
original: ../../sources/papers/minimax_m4_technical_report_2026_12.md
sources:
  - ../../sources/papers/minimax_m4_technical_report_2026_12.md
  - ../../sources/sites/minimax-m4.md
  - ../../sources/repos/minimax-m4.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/multi-expert-distillation.md
  - ../methods/ai-model-compression.md
title: "MiniMax-M4: Scaling Model Intelligence Under Compute Constraints / 算力受限下的模型能力扩展"
---

# MiniMax-M4: Scaling Model Intelligence Under Compute Constraints / 算力受限下的模型能力扩展

## 一句话定义

MiniMax-M4 是原生图文视频 MoE 模型；系统用稀疏注意力提前决定解码要读哪些历史缓存块，训练则先并行强化各领域专家，再把专长合入一个学生。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MoE | Mixture of Experts | 推理时按 token 路由到部分专家 |
| MSA2 | MiniMax Sparse Attention 2 | 提前筛选历史 KV 块，在选中 token 上计算注意力 |
| KV | Key–Value | 注意力解码时复用的键值状态 |
| HBM | High Bandwidth Memory | 与加速器靠得近的高带宽设备内存 |
| MOPD | Multi-Teacher On-Policy Distillation | 教师给学生实际采样的 token 打分 |

## 为什么重要

2.74T 总参数、66B 每 token 活跃参数和 1M token 上下文描述的是三个不同量。前两者分别关联权重驻留和每步激活计算，长上下文还要独立考虑并发会话的 KV 容量、I/O 和延迟。训练的 28 个领域教师也不等于 MoE 内部的路由专家。

## 核心机制

1. **MSA2 先选块，再做注意力。** 68 个注意力层使用 MSA2；轻量索引分支以块为粒度筛选因果历史，主分支对选中的 token 做精确 softmax，而不是对整个历史做精确注意力。共享 KV 的多查询注意力、索引键压缩和跨层提前两层选块共同缩小工作集。
2. **MFlashKV 预取冷块。** HBM 保存压缩索引、常驻块和近期或命中的历史 KV，长历史可以放在 SSD。提前选出的未命中块异步回填至预留 HBM 槽，后续注意力等全部所需块就绪才计算；读盘变慢会进入关键路径，不能外推为零延迟代价。
3. **训练先扩后收。** 在多个集群分别进行领域强化学习；随后学生在当前策略下生成交互轨迹，对应领域教师在相同上下文给相同已采样 token 打分。教师与学生的对数概率差提供密集监督，不需要让每个教师重新生成整条轨迹。阶梯式扩展轨迹长度用于控制长交互的训练开销。

下图依据技术报告图 2、3、11 和第 6.3 节整理，描述论文设计，不是公开实现的源码时序。

```mermaid
flowchart TD
  B["基础模型与多领域任务"] --> T["并行强化学习：领域教师"]
  B --> S["学生生成交互轨迹"]
  T --> D["同一上下文为已采样 token 打分"]
  S --> D
  D --> M["MOPD 汇入单一学生"]
  M --> I["MSA2 提前两层选择历史 KV 块"]
  I --> C{"所需块已驻留 HBM？"}
  C -->|否| P["异步从 SSD 预取缺失块"]
  C -->|是| A["在选中 token 上做注意力"]
  P --> A
```

## 工程实践

评估类似服务时，固定模型版本、量化精度、输入和输出长度，再扫描并发，分别报告首 token 延迟、每用户生成速率、芯片聚合吞吐、尾延迟、KV 命中率和 SSD I/O。若接入机器人智能体，把远端模型放在高层规划或离线分析，独立约束命令时效和权限，不让远端队列进入硬实时控制环。

### 源码运行时序图

**不适用**：官方入口 https://github.com/MiniMax-AI/MiniMax-M4 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 实验评测与对比

| 官方报告 | 正确解读 |
|---|---|
| 图 1：华为 Ascend 950DT 在约 100 token/s/用户工作点达到 1,589 token/s/芯片 | 用户输出速度与每芯片聚合吞吐是不同分母。NVIDIA 对照来自 SemiAnalysis InferenceX，不是同模型、同基础设施的硬件对照。 |
| 第 6.3 节：分阶段增加可用轨迹长度，对照一开始即使用全长度 | 结论属于报告所测任务和训练配方；不等同任意教师组合都会胜过各专长教师。 |
| 第 6.5–6.6 节：标准基准与长程编程、桌面交互等任务案例 | 区分定量基准与展示案例；软件环境结果不是机器人真机控制或安全证据。 |

## 结论

M4 的主要工程启示是同时对齐稀疏路由、缓存布局、存储预取和训练负载；不能用活跃参数数目估算整机容量，也不能把不同模型与设备之间的服务点对比读成芯片性能排序。

## 局限与风险

官方仓库公开报告与配图，README 仍注明权重将发布。当前没有可核实的 M4 权重下载、完整训练代码或随仓可运行推理入口；在线模型入口不等于本地可复现。报告也明确提到，高分不能保证真实桌面任务耗时低于人工，生成的三维资产也不自动具备物理保真性。本次没有调用 API，没有执行训练或推理，也没有复测服务基准。源码运行时序图不适用。

## 关联页面

- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)
- [多专家蒸馏](../methods/multi-expert-distillation.md)
- [模型压缩与推理优化](../methods/ai-model-compression.md)

## 参考来源

- [MiniMax-M4 技术报告核读归档](../../sources/papers/minimax_m4_technical_report_2026_12.md)
- [官方发布页归档](../../sources/sites/minimax-m4.md)
- [官方报告仓库及开放状态](../../sources/repos/minimax-m4.md)

## 推荐继续阅读

- [技术报告，重点见图 2、图 11 和第 6.3 节](https://github.com/MiniMax-AI/MiniMax-M4/blob/d9eb072eccf724f68ad96c53d0a57cd887d4843c/docs/MiniMax_M4_Technical_Report.pdf)
