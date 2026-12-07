---
type: entity
tags: [tool, robot-learning, sber-ai]
status: complete
updated: 2026-12-07
project_id: espada
code: https://github.com/frontier-ai-next/ESpaDa
original:
  - ../../sources/repos/espada.md
sources:
  - ../../sources/repos/espada.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/vla.md
summary: "ESpaDa 把单张 RGB 帧转为框、指向点、图注和带空间依据的问答，再通过匹配的仿真对照检验标注能否迁移到策略。"
---

# ESpaDa: Extracting Spatial Data from Internet Videos｜从第一视角 RGB 提取空间监督

## 一句话定义

ESpaDa 是 Frontier AI（Sber AI）发布的空间标注管线与迁移实验工具，将单张 RGB 图像转成框、指向点、场景说明和有位置依据的问答，不直接生成机器人的动作标签。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red, Green, Blue | 标注管线的单帧输入 |
| VQA | Visual Question Answering | 根据图像做物体、关系、位置等问答 |
| VLM | Vision-Language Model | 生成或审查标注的多模态模型 |
| VLA | Vision-Language-Action Model | 将观测与指令映射到机器人动作 |
| LoRA | Low-Rank Adaptation | 迁移示例中用于微调视觉语言骨干 |

## 为什么重要

网络视频能提供大量空间线索，却不天然带有关节动作和执行反馈。ESpaDa 把这类图像监督和真实策略训练隔开，便于比较空间问答、指向与图注各自能否改善操作，而非把标注数量直接当成控制收益。

## 流程总览

```mermaid
flowchart LR
  A["自备或从授权视频抽取 RGB 帧"] --> B["标签、定位、分割与物体几何"]
  A --> C["独立的整图图注分支"]
  B --> D["VLM 生成通用与空间问答"]
  C --> E["Judge 审查"]
  D --> E
  E --> F["结构校验后提交图像与 JSON"]
  F --> G["按场景隔离的迁移数据集"]
  G --> H["SmolVLM2 微调后比较 SmolVLA 策略"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant H as docker/run.sh
  participant E as docker/entrypoint.sh
  participant C as espada run
  participant R as AsyncDagRunner
  participant P as ProductionStageHandler
  participant V as 生成与审查 VLM
  H->>E: annotate，挂载输入和输出并加载环境
  E->>C: 验证两组端点配置和图像后运行
  C->>R: runner.py 发现样本并加载持久状态
  R->>P: 调度定位、分割、属性与几何
  R->>P: 调度图注和问答
  P->>V: 用独立角色生成及审查候选
  V-->>P: 返回候选和审核结果
  R->>P: validation 与 commit
  P-->>R: 落盘合格样本并记录阶段状态
```

输出分片中保留原图副本与 annotation JSON。另有 `smoke-espada spatial_reasoning`，将自己的空间问答导出转成场景隔离训练集，再走两个迁移笔记本，不能把它当成原论文表格复现。

## 工程实践

- 官方标注镜像针对 x86-64 Linux、NVIDIA GPU，需配置生成和审查两个可达的多模态 API 角色；两者会接收图像和提示。若涉及客户数据，应先核实发送权限和原图元数据。
- 官方指南记录 RTX 3090 24 GiB 上的 10 图标注样例，8 秒间隔最高采样 15,301 MiB，不是 8 GiB 卡可运行承诺，也不覆盖迁移训练。
- 迁移 Notebook 01 用 LoRA 微调 SmolVLM2-500M 并合并权重；Notebook 02 冻结骨干，使用同一 LIBERO 示范分别训练动作专家与状态投影器，同任务与匹配初态对照。默认 smoke 只验证流程，零成功同样可能是有效的 smoke。
- 本次 CPU 本地核验 CLI dry-run、3 项 CLI 配置测试、4 项模拟 VLM 重试测试；未调用生成服务、执行仿真或训练权重。

## 局限与风险

仓库开放自有标注代码和迁移示例（Apache-2.0），并非发布完整研究训练数据或论文全部输入。第三方软件与权重不能套用主项目许可，特别是 PerspectiveFields 对容器再分发有限制。未确认独立的论文全文，本文不转述没有公开原文支撑的性能结论；示例也不覆盖完整研究中的 LIBERO-PRO 和 RoboCasa365 等协议。

## 关联页面

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：对齐标注、版本、样本与场景划分。
- [视觉语言动作模型](../methods/vla.md)：区分视觉语言骨干迁移与动作专家训练。
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)：对应网络观看数据转空间监督，再做受控迁移评价。

## 参考来源

- [固定仓库、运行说明及测试记录](../../sources/repos/espada.md)
- [官方迁移指南](https://github.com/frontier-ai-next/ESpaDa/blob/4188383359e54cdcea31521f9b7402701e9081d0/transfer/README.md)

## 推荐继续阅读

- [官方 Docker 配置与两种 smoke 的区别](https://github.com/frontier-ai-next/ESpaDa/blob/4188383359e54cdcea31521f9b7402701e9081d0/docker/README.md)
