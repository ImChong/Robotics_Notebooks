---
type: entity
project_id: amazon-far-1-manipulation
project: https://far.amazon/blog/far-1-manipulation/
tags: [robot-learning, manipulation]
status: complete
updated: 2026-12-17
original:
  - ../../sources/blogs/amazon-far-1-manipulation.md
sources:
  - ../../sources/blogs/amazon-far-1-manipulation.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/manipulation.md
  - ./paper-amazon-far-1.md
  - ./amazon-far-ora-roma.md
summary: "多模态底座到多工位观察与回流。"
---

# Amazon FAR-1 Manipulation：通用操作与扫码跑量 | FAR-1 Manipulation: Toward Scalable and Deployable Physical AI

## 一句话定义

在 FAR-1 多模态底座上训练操作策略，用真机评测驱动复训。

## 英文缩写速查

- **SFT**：有监督微调。
- **OOD**：分布外条件。

## 为什么重要

这个案例把「多模态底座」和「多工位观察与回流」放在同条链路上；两端的数据与验收口径需要分开。

## 团队与署名

公告署名为 **Amazon FAR Technical Staff**。[官方贡献者 PDF](https://far.amazon/blog/far-1-manipulation/media/far-1-manipulation-core-contributors.pdf) 把模型训练、数据与算力基础设施、软硬件、仿真和运营支持分开记名，并分别列出 FAR-1 Manipulation 项目负责人与 FAR 团队负责人。组内按姓氏排序，不表示贡献先后。这是署名附件，不是操作模型的技术报告。

## 核心机制

在 FAR-1 多模态底座上训练操作策略，用真机评测驱动复训。每轮规模预训练之间做小步中训练消融；在 Scan Anything 工位取货、翻找条码、对准扫描窗口并分流异常品。当前操作头为 flow 路线，后续才计划切换纯离散动作；不同于 Ora 的已发布权重。

```mermaid
flowchart LR
  N0["多模态底座"] --> N1
  N1["动作预训练"] --> N2
  N2["中训练消融"] --> N3
  N3["真机闭环评测"] --> N4
  N4["多工位观察与回流"]
```

## 实验与评测

五轮预训练使六项真机平均子目标进度分 52%→92%，每任务按 10 回合评分；进度分不是整任务成功率。Scan Anything 四站同策略运行近四小时，1,089 个测试条码中 14 个见于训练；补货和硬件维修仍由人做。FAR-Draco 单站示例平均约 7 秒每周期，相当于 514 件/小时，并非四站马拉松的整体节拍或成功扫描数。

## 源码运行时序图

不适用。本次未核实可运行的官方实现；上图来自原文公开说明，不表示代码调用关系。

## 工程实践

复验优先锁定输入来源、机器人本体与执行条件，再按上面列出的协议比较。同一案例的平均得分、任务通过率与真机证据不可互换。

## 局限与风险

未核实 FAR-1 Manipulation 权重或训练实现公开。公开仪表板是作者测试，产品分布、异常料箱和停机须与指标一起解读。

## 结论

在 FAR-1 多模态底座上训练操作策略，用真机评测驱动复训。

- 复查训练和上线分别保留哪些模块。
- 记录评测分母与适用条件。
- 清楚标注相应代码、权重和公开验证的边界。

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [机器人操作](../tasks/manipulation.md)
- [FAR-1 底座](./paper-amazon-far-1.md)
- [Ora](./amazon-far-ora-roma.md)

## 参考来源

- [一手原文及核对记录](../../sources/blogs/amazon-far-1-manipulation.md)
- [作者项目页](https://far.amazon/blog/far-1-manipulation/)
- [Scan Anything 1.0 评测仪表板](https://far.amazon/blog/far-1-manipulation/artifacts/agentic-eval-report/evals/index.html)：合并运行按总计数除总时间，不平均各站速率。

## 推荐继续阅读

对照原文所列训练流程、对应的实验设置和限制；以官方材料而非本页数值替代验收。
