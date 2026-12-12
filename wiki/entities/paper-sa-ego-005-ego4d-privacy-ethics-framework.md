---
type: entity
project_id: paper-sa-ego-005-ego4d-privacy-ethics-framework
tags: [egocentric-vision, data-governance, privacy, awesome-egocentric-vision]
status: complete
updated: 2026-12-12
venue: "Ego4D Consortium Documentation"
summary: "Ego4D 联盟公开的隐私与伦理框架，将机构审批、知情同意、人工和自动去标识、复核与授权访问串成可追踪流程。"
related:
  - ./awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/robot-visual-perception.md
  - ../methods/visual-representation-learning.md
original:
  - ../../sources/sites/ego4d-consortium-privacy-ethics-audit.md
sources:
  - ../../sources/sites/ego4d-consortium-privacy-ethics-audit.md
  - ../../sources/papers/sun_awesome_ego_noarxiv_005_ego4d-privacy-ethics-framework.md
---

# Ego4D 隐私与伦理框架 | Ego4D Privacy & Ethics Framework

## 一句话定义

Ego4D 联盟数据采集和发布的治理方案，规定在每段第一视角数据进入发布集之前如何审批、同意、去标识、复核并控制访问。

## 英文缩写速查

| 缩写 | 英文全称 | 作用 |
| --- | --- | --- |
| IRB | Institutional Review Board | 参与机构的研究伦理审查 |
| PII | Personally Identifiable Information | 可能识别个人的信息 |
| IMU | Inertial Measurement Unit | 数据集中部分录制附带的惯性测量 |

## 为什么重要

穿戴相机除了交互对象还会拍到旁观者、车牌和室内信息；相同片段可能有音频、眼动或三维扫描。对 [机器人视觉感知](../methods/robot-visual-perception.md) 和 [视觉表征学习](../methods/visual-representation-learning.md) 来说，数据可读不等于可以自由使用或再分发。

## 核心机制

1. **采集前：** 联盟各机构登记研究协议、获得独立伦理批准，向佩戴者说明用途。佩戴者能选择活动、审阅和删除已录内容，且各站设定的审阅方式并不完全相同。
2. **采集后：** 人工先界定去标识范围，再对标记视频自动遮挡，最后由授权人员检查漏遮和误遮、必要时手工纠正。部分音频另行去除；弱化身份线索的责任仍在研究团队，不因佩戴者审阅而转移。
3. **发布时：** 允许保留可识别形象的例外须有适当同意或经批准的采集条件。官方 FAQ/数据页用许可与有时限的授权凭据控制使用，并保留报告去标识遗漏的渠道。

```mermaid
flowchart LR
  Review["机构审批和佩戴者知情同意"] --> Capture["参与者选择场景、可审阅或删除"]
  Capture --> Scope["人工检查并确定去标识范围"]
  Scope --> Auto["对标记视频做自动处理"]
  Auto --> QA["人工复核漏遮、误遮与必要修正"]
  QA --> Access["数据许可和限时授权"]
```

## 工程实践

- 把采集同意、参与者未遮挡许可、偶然出现在公共场景的非参与者及下游使用授权分开留档，不能相互替代。
- [Ego4D 官方说明](https://ego4d-data.org/docs/privacy/) 的 **612 小时**指含同意未遮挡参与者的视频，不代表画面所有第三方都同意，更不代表全库无遮挡。不能把遮挡当作完全匿名的证明。
- 联盟声明列举合作的遮挡软件以及 CVAT 等人工辅助工具，但没有提供一套可运行的官方端到端隐私管线源代码；不把通用工具当作该流程的实现，未读取任何受限数据。

## 评测证据与边界

正式声明报告人工复核每条送入自动遮挡处理的输出，用以纠正误遮与漏遮；未公布整个数据集的再识别风险估计或逐模态漏检指标。

## 与其他工作对比

主体 Ego4D 论文负责介绍采集规模与任务；这份独立的联盟声明用于查阅伦理审批、数据治理与访问流程，不能当作视觉模型论文。

## 常见误区与局限

去标识并不只指脸部遮挡，声音、地理背景等仍可能提供识别线索；数据授权不等于任何下游任务都获准。

## 结论

用研究审批、参与者控制、三阶段去标识和受控分发各自承担不同责任，不能只靠末端的自动遮挡工具。

## 推荐继续阅读

- [联盟声明](https://ego4d-data.org/pdfs/Ego4D-Privacy-and-ethics-consortium-statement.pdf) · [现行项目文档](https://ego4d-data.org/docs/privacy/)

## 关联页面与参考来源

- [Ego4D 联盟正式声明与文档核对](../../sources/sites/ego4d-consortium-privacy-ethics-audit.md)
- [Awesome Egocentric Vision](./awesome-egocentric-vision.md) 第 005 项
- [机器人视觉感知](../methods/robot-visual-perception.md) · [视觉表征学习](../methods/visual-representation-learning.md)
