---
type: overview
tags: [overview, survey, embodied-ai, open-source, technology-map]
status: complete
updated: 2026-12-22
related:
  - ../entities/paper-r2s-eval.md
  - ../entities/paper-robotok.md
  - ../entities/paper-egr.md
  - ../entities/paper-hint-robot-manipulation.md
  - ../entities/paper-sa-wam.md
  - ../entities/paper-physics-consistent-hrc-benchmark.md
  - ../entities/paper-safe-stop-humanoid.md
  - ../entities/paper-demomimic.md
  - ../entities/paper-tapvid-mv.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/papers/next500-20261212-rank-328.md
  - ../../sources/papers/health-rank500-349-robotok.md
  - ../../sources/papers/egr_arxiv_2609_03142.md
  - ../../sources/papers/hint_robot_manipulation_arxiv_2609_02653.md
  - ../../sources/papers/sa_wam_arxiv_2609_02531.md
  - ../../sources/papers/physics_consistent_hrc_benchmark_arxiv_2609_02402.md
  - ../../sources/papers/safe_stop_humanoid_arxiv_2609_02358.md
  - ../../sources/papers/demomimic_stanford_2026.md
  - ../../sources/papers/inbound-next200-053-paper-tapvid-mv.md
sources:
  - ../../sources/blogs/wechat_embodied_station_9_papers_resources_2026-09-06.md
  - ../../sources/raw/wechat_embodied_station_9_papers_resources_2026-09-06.md
summary: "依据具身智能小站 2026-09-06 九篇资源汇总，把近期工作读成数据检索、VLA 鲁棒、长视野意图、3D WAM、接触安全评测、人形急停、灵巧泛化与多视角几何九组。"
---

# 具身资源与可靠性：9 篇论文的阅读坐标

> **本页定位**：为 [具身智能小站 · 9篇具身智能新作资源汇总](https://mp.weixin.qq.com/s/LOvIa6vyWVntc8_UPzHAkg)（2026-09-06）提供 **按九类问题组织的阅读坐标**；不复述每篇方法细节。姊妹盘点见 [开源系统可靠性 8 篇](./open-source-system-reliability-8-papers-technology-map.md)、[开源可复现性 9 篇](./open-source-reproducibility-9-papers-technology-map.md)。

## 一句话定义

**竞争点正从「更大的策略模型」扩展到数据检索、感知鲁棒、空间几何、接触安全、可信评测与开源资产栈——每篇论文应对应唯一 `paper-*` 详情节点。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| R2S-Eval | Real-to-Sim Evaluation | 校准仿真 + VLM 偏好评测 |
| EGR | Evidence-Gated Regularization | VLA 模态纠缠正则 |
| WAM | World Action Model | 联合预测观测与动作 |
| HRC | Human-Robot Collaboration | 人机协作 |

## 为什么重要

检索、仿真校准与实机执行处在不同环节。各自的分数只能解释相应环节的变化。

- 公众号 9 篇覆盖 **评测 / 数据 / 鲁棒 / 长程 / 几何 / 安全 / 灵巧 / 感知** 全栈。
- **9 篇各有一页**，可逐篇点开核对资源与可靠性口径。

## 流程总览

```mermaid
flowchart TB
  subgraph DATA["数据与评测"]
    RT[RoboTok 互联网检索]
    R2S[R2S-Eval VLM 评测]
  end
  subgraph POLICY["策略与鲁棒"]
    EGR[EGR 模态门控]
    HINT[HINT 长视野意图]
    SAW[SA-WAM 3D WAM]
  end
  subgraph SAFE["安全与几何"]
    HRCB[Physics HRC 基准]
    SS[Safe-Stop 急停]
    TAP[TAPVid-MV 多视角跟踪]
    DM[DemoMimic 接触泛化]
  end
  DATA --> SYS[可扩展可信赖具身栈]
  POLICY --> SYS
  SAFE --> SYS
```

## 分组索引

### 数据扩展与可信评测

| # | 论文 | 开源（入库日） | 详情 | 原文记录 |
|---|------|---------------|------|---|
| 01 | R2S-Eval | **待发布** | [paper-r2s-eval](../entities/paper-r2s-eval.md) | [2609.03276](../../sources/papers/next500-20261212-rank-328.md) |
| 02 | RoboTok | **已开源** RoboTok-Code | [paper-robotok](../entities/paper-robotok.md) | [2609.03199](../../sources/papers/health-rank500-349-robotok.md) |

### VLA 鲁棒与长视野控制

| # | 论文 | 开源（入库日） | 详情 | 原文记录 |
|---|------|---------------|------|---|
| 03 | EGR | **待发布**（仓 Coming soon） | [paper-egr](../entities/paper-egr.md) | [2609.03142](../../sources/papers/egr_arxiv_2609_03142.md) |
| 04 | HINT | **待发布** | [paper-hint-robot-manipulation](../entities/paper-hint-robot-manipulation.md) | [2609.02653](../../sources/papers/hint_robot_manipulation_arxiv_2609_02653.md) |
| 05 | SA-WAM | **待发布** | [paper-sa-wam](../entities/paper-sa-wam.md) | [2609.02531](../../sources/papers/sa_wam_arxiv_2609_02531.md) |

### 接触安全、急停、灵巧与感知

| # | 论文 | 开源（入库日） | 详情 | 原文记录 |
|---|------|---------------|------|---|
| 06 | Physics HRC Benchmark | **部分/待发布** | [paper-physics-consistent-hrc-benchmark](../entities/paper-physics-consistent-hrc-benchmark.md) | [2609.02402](../../sources/papers/physics_consistent_hrc_benchmark_arxiv_2609_02402.md) |
| 07 | Safe-Stop | **待发布** | [paper-safe-stop-humanoid](../entities/paper-safe-stop-humanoid.md) | [2609.02358](../../sources/papers/safe_stop_humanoid_arxiv_2609_02358.md) |
| 08 | DemoMimic | **待发布**（复用） | [paper-demomimic](../entities/paper-demomimic.md) | [2609.01938](../../sources/papers/demomimic_stanford_2026.md) |
| 09 | TAPVid-MV | **部分开源** | [paper-tapvid-mv](../entities/paper-tapvid-mv.md) | [2609.01899](../../sources/papers/inbound-next200-053-paper-tapvid-mv.md) |

## 读法建议

1. **做策略自动评测** — [R2S-Eval](../entities/paper-r2s-eval.md) + [VLA](../methods/vla.md)。
2. **扩互联网示范** — [RoboTok](../entities/paper-robotok.md) + [Manipulation](../tasks/manipulation.md)。
3. **做多相机 VLA 鲁棒** — [EGR](../entities/paper-egr.md)。
4. **做长视野编排** — [HINT](../entities/paper-hint-robot-manipulation.md)。
5. **做 3D WAM** — [SA-WAM](../entities/paper-sa-wam.md) + [World Action Models](../concepts/world-action-models.md)。
6. **做护理接触评测** — [Physics Benchmark](../entities/paper-physics-consistent-hrc-benchmark.md)。
7. **做人形急停** — [Safe-Stop](../entities/paper-safe-stop-humanoid.md)。
8. **做灵巧单示范** — [DemoMimic](../entities/paper-demomimic.md)。
9. **做多视角 3D 跟踪** — [TAPVid-MV](../entities/paper-tapvid-mv.md)。

## 工程实践

用同一批真实轨迹查看 R2S-Eval 的时序帧与校准结果，再独立报告仿真和真机的完整回合数。对 RoboTok 先看检索出的运动是否相似，再将检索结果送进固定策略做任务测试。

## 局限与边界

视觉校准无法确认摩擦和接触一致。动态时间规整衡量轨迹相似性，不能直接证明检索到了正确意图。

## 关联页面

- [开源系统可靠性 8 篇](./open-source-system-reliability-8-papers-technology-map.md)
- [VLA](../methods/vla.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

盘点文章用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [具身智能小站 2026-09-06 九篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_resources_2026-09-06.md)
- [原始抓取](../../sources/raw/wechat_embodied_station_9_papers_resources_2026-09-06.md)

## 推荐继续阅读

- [公众号原文](https://mp.weixin.qq.com/s/LOvIa6vyWVntc8_UPzHAkg)
