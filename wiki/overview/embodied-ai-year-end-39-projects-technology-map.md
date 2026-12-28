---
type: overview
tags: [overview, survey, humanoid, embodied-ai-lab, wam, vla, motion-retargeting, loco-manipulation, technology-map, agent-infrastructure]
status: complete
updated: 2026-12-28
related:
  - ./humanoid-motion-control-30-papers-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../concepts/world-action-models.md
  - ../concepts/motion-retargeting.md
  - ../methods/robot-agent-harness.md
  - ../tasks/loco-manipulation.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
  - ../../sources/raw/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
summary: "具身智能研究室 2026-12-28 年末 39 项目盘点阅读坐标：覆盖五大方向（数据迁移/全身控制/物体交互/世界模型与策略/自主执行），25 项复用既有节点、14 项新建并通读一手全文。"
---

# 具身智能年末 39 项目技术地图（2026-12-28）

> **本页定位**：对应公众号 [具身智能研究室 · 年末 39 个新项目盘点](https://mp.weixin.qq.com/s/M6fdHCm7tk3KcwzC-vupMQ)（作者 Yuanxq，2026-12-28）的站内阅读坐标。**39/39 全部映射到唯一 canonical 实体页**：**25 项复用**本库已有页面，**14 项本次新建**并已逐篇通读 arXiv 一手全文与核查开源状态。

## 一句话定义

**这张年末地图按「动作数据与跨本体迁移 → 运动控制与全身行为 → 物体交互与全身操作 → 世界模型与通用动作策略 → 任务规划与长程自主执行」五条主线串起 39 个项目，展示具身智能如何从数据对齐一路走向闭环世界建模与物理时间 Harness。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World-Action Model | 联合预测未来视觉/潜状态与机器人动作的模型 |
| BFM | Behavior Foundation Model | 支持稀疏目标跟踪的全身行为基础模型 |
| FORL | First-Order Reinforcement Learning | 经可微仿真反向传播解析策略梯度的强化学习 |
| RAP | Robot Agent Protocol | XR-Harness 用于运行时本体发现与契约校验的三原语协议 |
| RUA | Robot-Use Agent | 面向机器人操作与调用工具的自主智能体 |

## 为什么重要

这 39 个项目恰好呈现 2026 年底具身智能的三个鲜明趋势：
1. **视频/第一视角数据向执行视角对齐**：不再只做运动学重定向，而是通过 TwinBox 双裁剪（MetHoR）、射线–深度噪声感知扩散（Comet）和控制器回放+视角重建（EgoTrack）消除人机分布错位。
2. **世界模型从「画得像」走向「能决策、能当考官」**：从效率优化（MEO-WM）、零阶控制后训练（Post-training WMs）、OOD RL（PAVXploreRL）、力反馈（ForceWorld）、像素化动作（Act by Drawing）、子目标想象（GoWAM）到规则/渲染解耦（State World Models）。
3. **系统底座与 Harness 成为一等公民**：大模型能力变强不会消灭物理幻觉，RAP 契约校验、原子围栏、快速触发器与实时动态评测（XR-Harness、RUABench、RoboQuiz 1.0）决定长程真机成功率。

## 流程总览

```mermaid
flowchart LR
  D1["01 动作数据与跨本体迁移 (5)"] --> D2["02 运动控制与全身行为 (4)"]
  D2 --> D3["03 物体交互与全身操作 (9)"]
  D3 --> D4["04 世界模型与通用动作策略 (13)"]
  D4 --> D5["05 任务规划与长程自主执行 (8)"]
```

## 五大方向完整索引（39/39）

> 粗体标出本次**新建并通读一手全文**的 14 项；其余 25 项为复用既有 3/3 canonical 节点。

### 01 · 动作数据与跨本体迁移（5 项：新建 3 / 复用 2）

| # | 项目 | 状态 / 开源核实 | 详情节点 |
|---|------|-----------------|----------|
| 01 | **MetHoR** | 新建 · 占位仓（待开源） | [paper-methor](../entities/paper-methor.md) |
| 02 | **Comet** | 新建 · `coming soon` | [paper-comet-egocentric-motion](../entities/paper-comet-egocentric-motion.md) |
| 03 | DexAnchor | 复用 | [paper-dexanchor](../entities/paper-dexanchor.md) |
| 04 | MooM | 复用 | [paper-moom](../entities/paper-moom.md) |
| 05 | **EgoTrack** | 新建 · 占位仓（`coming soon`） | [paper-egotrack](../entities/paper-egotrack.md) |

### 02 · 运动控制与全身行为（4 项：新建 1 / 复用 3）

| # | 项目 | 状态 / 开源核实 | 详情节点 |
|---|------|-----------------|----------|
| 06 | SteerWBC | 复用 | [paper-steerwbc](../entities/paper-steerwbc.md) |
| 07 | SeeBFM | 复用 | [paper-seebfm](../entities/paper-seebfm.md) |
| 08 | Hybrid Analytic Differentiability | 复用 | [paper-hybrid-analytic-differentiability](../entities/paper-hybrid-analytic-differentiability.md) |
| 09 | **DashFORL** | 新建 · 录用后开源 | [paper-dashforl](../entities/paper-dashforl.md) |

### 03 · 物体交互与全身操作（9 项：新建 1 / 复用 8）

| # | 项目 | 状态 / 开源核实 | 详情节点 |
|---|------|-----------------|----------|
| 10 | HOI2ROI | 复用 | [paper-hoi2roi](../entities/paper-hoi2roi.md) |
| 11 | 上海交大 Σ-0 | 复用 | [paper-sigma-0](../entities/paper-sigma-0.md) |
| 12 | 哈工大深圳 Σ₀ | 复用 | [paper-sigma0-hitsz-loco-manipulation](../entities/paper-sigma0-hitsz-loco-manipulation.md) |
| 13 | **Discovery-of-Action-Abstraction** | 新建 · 仅静态网站 | [paper-discovery-of-action-abstraction](../entities/paper-discovery-of-action-abstraction.md) |
| 14 | AGenCode | 复用 | [paper-agencode](../entities/paper-agencode.md) |
| 15 | GrimoDex | 复用 | [paper-grimodex](../entities/paper-grimodex.md) |
| 16 | FreeStrike | 复用 | [paper-freestrike](../entities/paper-freestrike.md) |
| 17 | MonoCatch | 复用 | [paper-monocatch](../entities/paper-monocatch.md) |
| 18 | AWKN-Mark | 复用 | [paper-awkn-mark](../entities/paper-awkn-mark.md) |

### 04 · 世界模型与通用动作策略（13 项：新建 8 / 复用 5）

| # | 项目 | 状态 / 开源核实 | 详情节点 |
|---|------|-----------------|----------|
| 19 | **MEO-WM** | 新建 · 未列代码 | [paper-meo-wm](../entities/paper-meo-wm.md) |
| 20 | **Post-training World Models for Control** | 新建 · 未列代码 | [paper-post-training-world-models-control](../entities/paper-post-training-world-models-control.md) |
| 21 | RoboForcing | 复用 | [paper-roboforcing](../entities/paper-roboforcing.md) |
| 22 | Pelican-Sim 2.0 | 复用 | [paper-pelican-sim-2-0](../entities/paper-pelican-sim-2-0.md) |
| 23 | **State World Models** | 新建 · **已开源（Apache-2.0）** | [paper-state-world-models](../entities/paper-state-world-models.md) |
| 24 | **PAVXploreRL** | 新建 · **已开源（无 LICENSE）** | [paper-pavxplorerl](../entities/paper-pavxplorerl.md) |
| 25 | **ForceWorld** | 新建 · 未列代码（ICLR 2027） | [paper-forceworld](../entities/paper-forceworld.md) |
| 26 | **Act by Drawing** | 新建 · 未列代码 | [paper-act-by-drawing](../entities/paper-act-by-drawing.md) |
| 27 | WAIM | 复用 | [paper-waim](../entities/paper-waim.md) |
| 28 | Visual Thought Action Model (VTA) | 复用 | [paper-visual-thought-action-model](../entities/paper-visual-thought-action-model.md) |
| 29 | Cosmos-Latent-Policy | 复用 | [paper-cosmos-latent-policy](../entities/paper-cosmos-latent-policy.md) |
| 30 | **GoWAM** | 新建 · **已开源（MIT）** | [paper-gowam](../entities/paper-gowam.md) |
| 31 | **NaviWAM** | 新建 · 未列代码 | [paper-naviwam](../entities/paper-naviwam.md) |

### 05 · 任务规划与长程自主执行（8 项：新建 1 / 复用 7）

| # | 项目 | 状态 / 开源核实 | 详情节点 |
|---|------|-----------------|----------|
| 32 | **XR-Harness** | 新建 · **已开源（MIT）** | [paper-xr-harness](../entities/paper-xr-harness.md) |
| 33 | Native-RUA | 复用 | [paper-native-rua](../entities/paper-native-rua.md) |
| 34 | StreamRUA | 复用 | [paper-streamrua](../entities/paper-streamrua.md) |
| 35 | PEAR-Go | 复用 | [paper-pear-go](../entities/paper-pear-go.md) |
| 36 | WBC-Agent | 复用 | [paper-wbc-agent](../entities/paper-wbc-agent.md) |
| 37 | Body-of-Thought | 复用 | [paper-body-of-thought](../entities/paper-body-of-thought.md) |
| 38 | RUABench | 复用 | [paper-ruabench](../entities/paper-ruabench.md) |
| 39 | RoboQuiz 1.0 | 复用 | [paper-roboquiz-1](../entities/paper-roboquiz-1.md) |

## 工程实践与局限

### 与一手原文核对的关键提醒

- **非 12 月下旬首发条目**：公众号盘点称「最近新项目」，实际 **PAVXploreRL**（`2607.16602`）首发于 2026-07-18（v3 2026-09-10），**State World Models**（`2610.26811`）首发于 2026-10-19（v2 2026-12-13）。
- **可运行代码核实**：14 项新建项目中仅有 **4 项** 提供可运行实现（`StateWorldModel`、`PAVXploreRL`、`GoWAM`、`xr-harness`）；`MetHoR`、`EgoTrack` 为占位仓库，`Discovery-of-Action-Abstraction` 为纯静态网站仓库。
- **既有仓库链接差异提示**：既有节点 [paper-steerwbc](../entities/paper-steerwbc.md) 的 `code:` 为 `SteerWBC/steerwbc.github.io`，公众号所列仓库为 `zhangjingze21/SteerWBC`，已登记于来源归档供后续复查。

## 关联页面

- [人形运动控制 30 篇技术地图（2026-09-18）](humanoid-motion-control-30-papers-technology-map.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)
- [世界–动作模型](../concepts/world-action-models.md)
- [动作重定向](../concepts/motion-retargeting.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [移动操作](../tasks/loco-manipulation.md)

## 参考来源

- [具身智能研究室年末 39 项目盘点（公众号来源归档）](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)
- [公众号原文抓取落盘](../../sources/raw/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [公众号原文（2026-12-28）](https://mp.weixin.qq.com/s/M6fdHCm7tk3KcwzC-vupMQ)
- [WAM 纵深路线](../../roadmap/depth-wam.md)
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)
