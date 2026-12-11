---
type: entity
project_id: sunday-memo-home-beta
project: https://www.sunday.ai/blog/beta
institutions:
  - sunday-robotics
tags: [sunday-robotics, home-robot, mobile-manipulation, laundry-folding, evaluation]
status: complete
updated: 2026-12-08
related:
  - ./sunday-robotics.md
  - ./sunday-robotics-act1.md
  - ./sunday-robotics-act2.md
  - ../tasks/manipulation.md
  - ../methods/ai-benchmark-evaluation.md
  - ../concepts/robotics-solve-standard.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
summary: "Sunday Memo 家庭 Beta 将 ACT-2 叠衣与分类部署到 20 户家庭，披露任务时间口径的自主占比、人类接管、家庭偏好和整机评估流程。"
sources:
  - ../../sources/blogs/sunday_memo_beta_deployment_2026-12-03.md
  - ../../sources/blogs/sunday_act2_preview.md
  - ../../sources/sites/sunday-robotics.md
original:
  - ../../sources/blogs/sunday_memo_beta_deployment_2026-12-03.md
---

# Sunday Memo 家庭 Beta：叠衣部署与整机验证 / Bringing Intelligence Home

## 一句话定义

Memo 家庭 Beta 是 Sunday 晚于七月 ACT-2 预览的一次真实家庭试点，验证同一模型怎样在不做每户后训练的前提下，根据家庭偏好折叠并分类衣物。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ACT-2 | ACT-2（官方模型名） | 在 Memo 上部署的通用策略 |
| OTA | Over-the-Air Update | 试点期间向机队推送更新 |
| LiDAR | Light Detection and Ranging | 临时采集真值深度的设备，不是已验证的纯相机部署 |
| A/A | Identical-Variant Comparison | 同版本反复比较，估计硬件、环境、操作员方差 |

## 为什么重要

一次按规则判分的叠衣试验，不等于机器人每天在家中连续工作。真实试点暴露的是启动方式、家庭偏好、接管、导航和充电等整机问题，不能用一个成功率全部代替。

## 核心原理

- **个性化作为输入。** 伴侣 App 配置叠放分类；团队称 ACT-2 可将 20 多种衣物按偏好分入 4 堆，不更新每户权重。语音、按键与 App 都可启动，App 另提供任务进度；试点中平均每周发布两次 OTA。
- **评估逐步增加成本和真实性。** 先用训练指标与仿真筛查，再固定衣物、起始状态和计分做定向验证，最后用办公室和员工家庭做整机持续测试，覆盖导航、交互、充电与恢复。团队以 A/A 刻画已知方差，再用于候选与基线的 A/B。
- **软硬件协同。** 部署前整机老化、振动和重复运动测试后校准；试点临时 LiDAR 用于采集深度标注，纯相机感知是后续用途，不能当成已在本次部署中验证的配置。

```mermaid
flowchart LR
  Pref["家庭通过 App 设置分类偏好"] --> Model["ACT-2 接收偏好并执行"]
  QA["仿真筛查、定向验证、整机耐久"] --> Model
  Model --> Home["家庭叠衣、分类与接管记录"]
  Home --> Feedback["回收问题与家庭反馈"]
  Feedback --> QA
  QA --> OTA["通过后向机队推送 OTA"]
  OTA --> Model
```

## 工程实践

| 对外指标 | 分母和范围 |
|---|---|
| 七月 ACT-2 预览：99.1% | 785 次按协议计分的自主叠衣尝试，是成功率 |
| 十二月 Memo Beta：99.8% | 20 户、121 次叠衣任务、1,860 件衣服的总任务时长中未由遥操作控制的比例；不是成功率 |
| Beta 机械故障记录为零 | 公司报告的数周试点观察；不能推算长期机队故障率 |

做家庭部署验收时，按任务分别报完成率、接管次数及时间、失败恢复、更新版本和在役小时。把出厂硬件标定与部署后模型微调区分开，避免用「每户不训练」掩盖整机准备和运维成本。源码运行时序图：**不适用**（闭源部署报告，未公开训练/推理代码、权重或逐户试点日志）。

### 源码运行时序图

**不适用**：已核对官方站点或技术博客，该项目当前属于闭源研发/商业产品路线，未公开源码、权重或训练脚本。

## 局限与风险

以上是厂商自报，不是随机家庭样本或第三方认证。该期家庭试点聚焦叠衣和分类，其他家务演示不等于 Beta 已支持。未核实公开训练代码、权重或逐次日志，未复跑。官方 Beta 页当时开放申请，未开放一般销售；不据此推断地区资格。

## 关联页面

- [周日机器人（Sunday Robotics）](sunday-robotics.md) — 公司总览、Memo 27-DoF 规格与 48h 数据飞轮
- [ACT-1（零机器人数据基础模型）](sunday-robotics-act1.md) — 1:1 手套共设计与 Skill Transform 零遥操作起点
- [ACT-2 模型预览与叠衣 Solve](sunday-robotics-act2.md)
- [机器人操作](../tasks/manipulation.md)
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [Robotics Solve 标准](../concepts/robotics-solve-standard.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [Memo Beta 技术报告归档](../../sources/blogs/sunday_memo_beta_deployment_2026-12-03.md)
- [ACT-2 预览归档](../../sources/blogs/sunday_act2_preview.md)
- [Sunday Robotics 官网与开源核查](../../sources/sites/sunday-robotics.md)

## 推荐继续阅读

- [Sunday Beta 部署技术报告](https://www.sunday.ai/blog/beta)
- [Beta Program 官方 FAQ 与报名入口](https://www.sunday.ai/beta-program)
