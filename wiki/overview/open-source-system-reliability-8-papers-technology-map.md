---
type: overview
tags: [overview, survey, embodied-ai, open-source, system-reliability, technology-map]
status: complete
updated: 2026-12-12
related:
  - ../entities/paper-hint-robot-manipulation.md
  - ../entities/paper-sa-wam.md
  - ../entities/paper-physics-consistent-hrc-benchmark.md
  - ../entities/paper-safe-stop-humanoid.md
  - ../entities/paper-demomimic.md
  - ../entities/paper-tapvid-mv.md
  - ../entities/paper-test-time-intelligence-survey.md
  - ../entities/paper-pact-hrc-action-admission.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/blogs/wechat_embodied_station_8_papers_open_source_2026-09-03_fulltext_audit_20261212.md
  - ../../sources/blogs/wechat_embodied_station_8_papers_open_source_2026-09-03.md
  - ../../sources/raw/wechat_embodied_station_8_papers_open_source_2026-09-03.md
summary: "依据具身智能小站 2026-09-03 八篇盘点，把近期工作读成长视野意图、3D WAM、接触安全基准、人形急停、灵巧泛化、多视角跟踪、测试时智能与证据融合八组。"
original:
  - ../../sources/blogs/wechat_embodied_station_8_papers_open_source_2026-09-03_fulltext_audit_20261212.md
---

# 开源系统可靠性：8 篇论文的阅读坐标

> **本页定位**：为 [具身智能小站 · 具身智能机器人最新开源论文速览](https://mp.weixin.qq.com/s/-UqboKHaoG5eu79u9XQU0w)（2026-09-03）提供 **按八类问题组织的阅读坐标**；不复述每篇方法细节。姊妹盘点见 [开源可复现性 9 篇](./open-source-reproducibility-9-papers-technology-map.md)、[接触丰富操作 7 篇](./contact-rich-manipulation-7-papers-technology-map.md)、[开源系统闭环 7 篇](./open-source-system-loop-7-papers-technology-map.md)。

## 一句话定义

**具身智能的竞争点正从单一模型能力扩展到系统级可靠性：意图保持、3D 世界模型、接触安全评测、急停可恢复性、灵巧迁移、多视角几何、部署期自改进与证据可计数融合。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 联合预测未来观测与动作 |
| HRC | Human-Robot Collaboration | 人机协作 |
| TTI | Test-Time Intelligence | 测试时智能统一视角 |
| TAP | Tracking Any Point | 任意点跟踪 |

## 为什么重要

- 公众号把 8 篇串在「开源入口 + 系统闭环可靠性」叙事里。
- **8 篇各有一页**，可逐篇点开核对方法与开源状态。
- 把 8 篇放在一页里横向对照，省去逐篇翻找。

## 流程总览

```mermaid
flowchart TB
  subgraph INTENT["意图与动作"]
    HINT[HINT 长视野意图]
    DM[DemoMimic 接触泛化]
  end
  subgraph WORLD["世界与感知"]
    SAW[SA-WAM 3D WAM]
    TAP[TAPVid-MV 多视角跟踪]
  end
  subgraph SAFETY["安全与评测"]
    HRCB[Physics HRC Benchmark]
    SS[Safe-Stop 人形急停]
    PACT[PACT 证据准入]
  end
  subgraph DEPLOY["部署期智能"]
    TTI[TTI Survey]
  end
  INTENT --> SYS[可复现系统闭环]
  WORLD --> SYS
  SAFETY --> SYS
  DEPLOY --> SYS
```

## 分组索引

### 长视野意图与灵巧操作

| # | 论文 | 开源（入库日） | 详情 |
|---|------|---------------|------|
| 01 | HINT | **待发布** | [paper-hint-robot-manipulation](../entities/paper-hint-robot-manipulation.md) |
| 05 | DemoMimic | **待发布**（复用既有页） | [paper-demomimic](../entities/paper-demomimic.md) |

### 3D 世界模型与多视角感知

| # | 论文 | 开源（入库日） | 详情 |
|---|------|---------------|------|
| 02 | SA-WAM | **待发布** | [paper-sa-wam](../entities/paper-sa-wam.md) |
| 06 | TAPVid-MV | **部分开源**（基准/Perpetua 经项目页） | [paper-tapvid-mv](../entities/paper-tapvid-mv.md) |

### 接触安全、急停与证据融合

| # | 论文 | 开源（入库日） | 详情 |
|---|------|---------------|------|
| 03 | Physics-Consistent HRC Benchmark | **部分/待发布** | [paper-physics-consistent-hrc-benchmark](../entities/paper-physics-consistent-hrc-benchmark.md) |
| 04 | Safe-Stop | **待发布** | [paper-safe-stop-humanoid](../entities/paper-safe-stop-humanoid.md) |
| 08 | PACT | **已开源** `ZekaiJ/PACT` | [paper-pact-hrc-action-admission](../entities/paper-pact-hrc-action-admission.md) |

### 部署期自改进

| # | 论文 | 开源（入库日） | 详情 |
|---|------|---------------|------|
| 07 | TTI Survey | **已开源** Awesome 列表 | [paper-test-time-intelligence-survey](../entities/paper-test-time-intelligence-survey.md) |

## 读法建议

1. **做长视野 VLA 编排** — 从 [HINT](../entities/paper-hint-robot-manipulation.md) 入手，对照 [VLA](../methods/vla.md)。
2. **做 3D-aware 策略** — [SA-WAM](../entities/paper-sa-wam.md) + [World Action Models](../concepts/world-action-models.md)。
3. **做护理/接触 HRC** — [Physics Benchmark](../entities/paper-physics-consistent-hrc-benchmark.md) 评物理，[PACT](../entities/paper-pact-hrc-action-admission.md) 管准入。
4. **做人形安全** — [Safe-Stop](../entities/paper-safe-stop-humanoid.md) 与 [Humanoid Locomotion](../tasks/humanoid-locomotion.md)；同日窗口的落脚/里程计姊妹节点见 [三篇坐标](./g1-foothold-safe-stop-focus-technology-map.md)。
5. **做灵巧单示范** — [DemoMimic](../entities/paper-demomimic.md)（既有 complete 页）。
6. **做多相机感知** — [TAPVid-MV](../entities/paper-tapvid-mv.md)。
7. **梳理部署期方法版图** — [TTI Survey](../entities/paper-test-time-intelligence-survey.md)。

## 关联页面

- [VLA](../methods/vla.md)
- [World Action Models](../concepts/world-action-models.md)
- [Manipulation](../tasks/manipulation.md)
- [Humanoid Locomotion](../tasks/humanoid-locomotion.md)

## 工程实践

按失效点选对照：指令中断后仍要维持目标，看 HINT；需要从示范迁移，另查 DemoMimic；关心多视角时序对应，单独读 TAPVid-MV。涉及人员在场时先拆开场景物理一致性、停止动作和动作准入三个验证问题，不把它们当成同一成功率。

## 局限与风险

SA-WAM 的场景预测、HRC Benchmark 的测试场景与 PACT 的动作准入分别覆盖不同接口。TTI 有公开阅读清单不是评测资产发布；Safe-Stop 的论文/演示也不等于对任意机器人认证。

## 参考来源
- [具身智能小站 2026-09-03 八篇盘点](../../sources/blogs/wechat_embodied_station_8_papers_open_source_2026-09-03.md)
- [原始抓取](../../sources/raw/wechat_embodied_station_8_papers_open_source_2026-09-03.md)

## 推荐继续阅读

- [公众号原文](https://mp.weixin.qq.com/s/-UqboKHaoG5eu79u9XQU0w)
