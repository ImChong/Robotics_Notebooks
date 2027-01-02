---
type: entity
project_id: robot-matched-soft-fingers-for-umi
tags:
  - paper
  - tactile
  - dexterous
status: complete
updated: 2027-01-02
arxiv: "2611.03779"
project: https://lute-corp.github.io/soft-yubi-site/
code: https://github.com/lute-corp/soft-yubi
related:
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/dexterous-kinematics.md
  - ../concepts/embodied-data-collection-four-layers-taxonomy.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
original:
  - ../../sources/papers/robot_matched_soft_fingers_for_umi_arxiv_2611_03779.md
sources:
  - ../../sources/papers/robot_matched_soft_fingers_for_umi_arxiv_2611_03779.md
  - ../../sources/repos/robot_matched_soft_fingers_for_umi.md
  - ../../sources/sites/robot-matched-soft-fingers-for-umi.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "Robot-Matched Soft Fingers for UMI（arXiv:2611.03779）：让手持采集器使用与机器人匹配的柔软斜置夹指，通过可见形变传达接触线索；用多物体抓放研究相机配置与中间训练对新物体适配的影响。"
authors:
  - "Kobi Kelemen"
  - "Tomasz Niedziałkowski"
  - "Marcin Paszczak"
  - "Victoriano Montesinos"
---

# Robot-Matched Soft Fingers for UMI（arXiv:2611.03779）

**Robot-Matched Soft Fingers for UMI**（*Robot-Matched Soft Fingers for UMI Data Collection: Lessons from 100 Hours of Pick and Place*，[arXiv:2611.03779](https://arxiv.org/abs/2611.03779)，[项目页](https://lute-corp.github.io/soft-yubi-site/)，[代码](https://github.com/lute-corp/soft-yubi)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「触觉与灵巧操作」组。

> 署名核对（2027-01-02）：[arXiv:2611.03779v1 作者元数据](https://arxiv.org/abs/2611.03779v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**让手持采集器使用与机器人匹配的柔软斜置夹指，通过可见形变传达接触线索；用多物体抓放研究相机配置与中间训练对新物体适配的影响。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Robot-Matched Soft Fingers for UMI | Robot-Matched Soft Fingers for UMI Data Collection: Lessons from 100 Hours of Pick and Place | 本文方法 / 基准的简称 |
| UMI | Universal Manipulation Interface | 手持通用操作采集接口 |

## 为什么重要

- 把软指形变变成可见的接触线索。
- 开放范围：公开夹指设计及数据转换实现；不等于提供策略训练和真机程序。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

采集端与机器人端复用夹指几何、材质和相机位置；软指形变是 RGB 可观察的接触代理，不是校准力测。相对位姿和各自重力方向构成 17 维状态；每次动作块相对当前执行器位姿锚定，而非固定到录像原点。

## 源码运行时序图

固定仓库 172165782ba17ed3517b9382880d16cd4eb80fee 的 `src/soft_yubi/cli.py` 是数据转换入口，不是策略推理：

```mermaid
sequenceDiagram
  participant C as soft-yubi CLI
  participant W as 转换 worker
  participant F as UMI 规则
  participant M as LeRobot 合并
  C->>C: 枚举 MCAP 与同目录 meta.json
  C->>W: 转换为单轨迹数据
  W-->>C: 返回转换结果和错误
  C->>F: 过滤轨迹
  F-->>C: 返回通过集合
  C->>M: 合并至临时目录
  C->>C: 重命名为请求的输出目录
```

## 实验与评测

53 个物体的整体数据报告 99.7 小时；中训物体集合的原始录制是 100.99 小时，筛后保留 92.03 小时。R1 Pro 上五种分布内物体比较，保留顶相机时 60%、移除时 47%；在四个留出物体做数据微调后，多任务中训对照由 35% 至 57%。R1 Lite 主要用于其本身遥操数据条件，不能合并解释。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**把软指形变变成可见的接触线索：让手持采集器使用与机器人匹配的柔软斜置夹指，通过可见形变传达接触线索；用多物体抓放研究相机配置与中间训练对新物体适配的影响。**

1. 开放边界：作者公开的是硬件与数据处理；当前时序只验证转换代码。
2. 核心机制：让手持采集器使用与机器人匹配的柔软斜置夹指，通过可见形变传达接触线索；用多物体抓放研究相机配置与中间训练对新物体适配的影响。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

把 MCAP 同步到 30 Hz 并检查传感流断续、工具中心、视角缺失、夹爪开合和工作空间。留出对象之外的泛化不能凭采集量推断：既要匹配夹指，也要验证目标平台可达。

## 局限与风险

手指形变是间接接触信号。顶视实验和少量留出对象不能证明任意新手、平台或物体的泛化；R1 Lite 工作空间对同批 UMI 数据覆盖不足。

## 关联页面

- [tactile-sensing](../concepts/tactile-sensing.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [embodied-data-collection-four-layers-taxonomy](../concepts/embodied-data-collection-four-layers-taxonomy.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)
- [Manipulation](../tasks/manipulation.md)：围绕多物体抓放操作任务开展百小时级研究，探索软夹指可见形变线索、相机视角与中间训练对新物体泛化的作用。
- [机器人学习数据管线 · Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)：在手持 UMI 数据采集硬件端匹配机器人同款柔顺斜置夹指，从采集管线源头引入可观测的物理接触形变表征。

## 参考来源

- [robot_matched_soft_fingers_for_umi_arxiv_2611_03779.md](../../sources/papers/robot_matched_soft_fingers_for_umi_arxiv_2611_03779.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.03779](https://arxiv.org/abs/2611.03779)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.03779)
- [项目页](https://lute-corp.github.io/soft-yubi-site/)
- [https://github.com/lute-corp/soft-yubi](https://github.com/lute-corp/soft-yubi)
