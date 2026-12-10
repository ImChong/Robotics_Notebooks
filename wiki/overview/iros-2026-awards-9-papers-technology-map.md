---
type: overview
tags: [overview, iros-2026, technology-map, manipulation, planning, world-model]
status: complete
updated: 2026-12-10
related:
  - ../entities/paper-lt-mem.md
  - ../entities/paper-flatness-preserving-quadrotor-formation.md
  - ../entities/paper-notebook-latent.md
  - ../entities/paper-notebook-steadytray.md
  - ../entities/paper-sa-2605-24934-humanego-zero-shot-robot-learning-from-minutes-o.md
  - ../entities/paper-msdp.md
  - ../entities/paper-iflax.md
  - ../entities/paper-vap-tamp.md
  - ../entities/paper-mu0-wm.md
  - ../overview/iros-2026-six-trends-technology-map.md
sources:
  - ../../sources/blogs/wechat_iros_2026_awards_9_papers_2026-10-02.md
original:
  - ../../sources/blogs/wechat_iros_2026_awards_9_papers_2026-10-02.md
summary: "具身智能研究室 IROS 2026 九项获奖/高关注论文：记忆、编队、人形运动/操作、人类视频、多感官 RL、神经符号规划、主动感知 TAMP、3D 轨迹 WM。"
---

# IROS 2026 九篇获奖论文：阅读地图

> **本页定位**：[具身智能研究室 · IROS 2026 最佳论文揭晓](https://mp.weixin.qq.com/s/iNL8tMNdUA87-xU3vzy9Ig)（2026-10-02）九篇 **独立详情节点** 索引。

## 一句话定义

**IROS 2026 主会/workshop 获奖线同时覆盖「长期记忆、毫秒级传统控制+学习、人形 loco-manip、人类视频与轨迹 WM、接触 RL 表示、执行期 TAMP」——没有单一赢家范式。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IROS | IEEE/RSJ International Conference on Intelligent Robots and Systems | 智能机器人与系统旗舰会议 |
| TAMP | Task and Motion Planning | 任务与运动规划 |
| WM | World Model | 世界模型 |
| WS | Workshop | 研讨会论文/奖项 |

## 为什么重要（为何单独做这张地图）

- 公众号一次列齐 **9 项不同奖项**；需要按 **问题类型** 而非奖项名称检索。
- **9/9 各有一页**，可核对 arXiv 与开源状态。

## 核心原理：结构与流程图

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["IROS 九篇资料"]
    N1["记忆与规划"]
    N2["运动与编队"]
    N3["操作与多感官"]
    N4["数据与世界模型"]
    N5["独立论文节点"]
    N6["按目标继续深读"]
    N0 --> N1
    N0 --> N2
    N0 --> N3
    N0 --> N4
    N1 --> N5
    N2 --> N5
    N3 --> N5
    N4 --> N5
    N5 --> N6
```

## 节点索引

| # | 奖项（文内） | 详情页 | 一句话 |
|---|-------------|--------|--------|
| 01 | 最佳论文 | [lt-mem](../entities/paper-lt-mem.md) | Live/Delta/Meta 波动性感知长期场景记忆 + LT-VQA。 |
| 02 | 最佳学生论文 | [flatness-preserving-quadrotor-formation](../entities/paper-flatness-preserving-quadrotor-formation.md) | 保平坦性编队残差 + FBL，5 ms 环、−31% 跟踪误差。 |
| 03 | 最佳娱乐与游乐 | [latent（人形网球）](../entities/paper-notebook-latent.md) | 不完整人类动作 → latent 技能空间 + LAB，G1 真机对打。 |
| 04 | 移动操作最佳 | [steadytray](../entities/paper-notebook-steadytray.md) | ReST-RL：行走 base + 托盘稳定残差，G1 端盘。 |
| 05 | WORLDS WS 最佳 | [humanego](../entities/paper-sa-2605-24934-humanego-zero-shot-robot-learning-from-minutes-o.md) | ~30 min 人类 ego → ICT + flow matching 零样本真机。 |
| 06 | IARL WS 最佳学生 | [msdp](../entities/paper-msdp.md) | 视觉+力+本体 MAE 预训练 + 非对称 RL，接触真机。 |
| 07 | ReS AI WS 最佳 | [iflax](../entities/paper-iflax.md) | 在线双层物体重要性 + 3R 符号规划，Spot 验证。 |
| 08 | Full-Shift Co-Workers WS 最佳 | [vap-tamp](../entities/paper-vap-tamp.md) | 场景图 TAMP + VLM 谓词验证与主动视点。 |
| 09 | RoboWoMo WS 最佳 | [mu0-wm](../entities/paper-mu0-wm.md) | 3D 交互轨迹 WM + TraceExtract，冻结 WM 接动作专家。 |

## 工程实践与局限

- **按问题检索：** 需长程场景记忆与 TAMP 规划直接对照 LT-Mem / iFlax / VAP-TAMP，需端到端人形运动控制/操作再下钻 LATENT / SteadyTray / MSDP 等详情节点。
- **局限：** 奖项归类沿用盘点文章口径，各篇实验消融与真机约束须回到独立实体页与论文全文核验。

## 关联页面

- [IROS 2026 六趋势解读（AI 科技评论）](../overview/iros-2026-six-trends-technology-map.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [轨迹优化 / TAMP](../methods/trajectory-optimization.md)
- [loco-manipulation](../tasks/loco-manipulation.md)

## 参考来源

- [IROS 2026 九篇获奖盘点（公众号）](../../sources/blogs/wechat_iros_2026_awards_9_papers_2026-10-02.md)

## 推荐继续阅读

- IROS 2026 官网：<https://iros2026.org/>
