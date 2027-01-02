---
type: entity
tags: [paper, vla, test-time, retrieval, kaist]
status: complete
updated: 2027-01-02
arxiv: "2608.17484"
summary: "Reuse Before You Retrieve（arXiv:2608.17484，KAIST）：诊断 headroom vs complementarity；TTA 重采样 vs 检索示范。"
original: ../../sources/papers/reuse_before_you_retrieve_tta_vla_arxiv_2608_17484.md
sources:
  - ../../sources/papers/reuse_before_you_retrieve_tta_vla_arxiv_2608_17484.md
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-17_part1.md
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/vla-weekly-trends-2026-08-17-part1-technology-map.md
authors:
  - "Yuhwan Jeong"
  - "Kuk-Jin Yoon"
---

# Reuse Before You Retrieve

**Reuse Before You Retrieve: Diagnosing Headroom and Complementarity for Test-Time Augmentation of Embodied Multimodal Policies**（arXiv:[2608.17484](https://arxiv.org/abs/2608.17484)）— **韩国科学技术院（KAIST）**。多模空间 [2026.08.17–08.23 周报](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-17_part1.md) 策展条目；细节以 arXiv 为准。

> 署名核对（2027-01-02）：[arXiv:2608.17484v1 作者元数据](https://arxiv.org/abs/2608.17484v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

诊断 headroom vs complementarity；TTA 重采样 vs 检索示范。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| RL | Reinforcement Learning | 强化学习后训练或微调 |
| TTA | Test-Time Augmentation / Adaptation | 测试时增强或适配 |
| SR | Success Rate | 任务成功率 |
| LIBERO | LIBERO Benchmark | 常见操作仿真基准套件 |

## 为什么重要

- 纳入 [一周 VLA 趋势（2026.08.17 第一篇）](../overview/vla-weekly-trends-2026-08-17-part1-technology-map.md) 横切面索引。
- 与 [VLA](../methods/vla.md) 方法页及同周其他 **16/16 独立 canonical 节点** 交叉对照。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["冻结策略 rollout"]
    N1["可恢复余量"]
    N2["外部动作先验"]
    N3["检索互补性"]
    N4["重试候选排序"]
    N5["检索增强"]
    N6["任务成功评测"]
    N0 --> N1
    N2 --> N3
    N1 --> N4
    N3 --> N5
    N4 --> N6
    N5 --> N6
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 韩国科学技术院（KAIST） |
| **评测** | LIBERO、SimplerEnv-Bridge、LIBERO-Occ |
| **开源** | 待核实（截至 2026-09-29） |

## 评测与指标

- **两个诊断量：** **可恢复余量（recoverable headroom）**——策略自身随机 rollout 中是否已有更好行为；**检索互补性（retrieval complementarity）**——外部动作先验是否填补了可测缺口。
- **选择器：** episode 级重试选择器（可重试或并行执行），在 **LIBERO** 上对所有被测 VLA 骨干都有收益，最高 **+21.0 个成功率点**，且与可恢复余量紧密相关（数值摘自 arXiv 摘要，完整表格与基线设定以原文为准）。
- **迁移与鲁棒：** 迁到另一机器人与模拟器（SimplerEnv-Bridge）仍有效；观测降质（LIBERO-Occ）下依旧有效。
- **反例：** 自回归 [OpenVLA](./paper-openvla.md) 说明「有余量」不等于「能给候选 rollout 排序」。检索只对动作先验缺口最大的策略有效，与选择器叠加还有额外收益。

## 与其他工作对比

| 维度 | 本文 | 对照 |
|------|------|------|
| 测试时手段 | 采样重试 vs 外部检索，先诊断再选 | [FabriMAE](./paper-fabrimae-vla-self-eval.md)：用内部注意力熵在多候选中选动作 |
| 是否改参数 | 冻结策略 | [RoboTTT](./paper-robottt-test-time-training-vla-context.md)：测试时训练 fast weights |
| 在线修正 | episode 级选择 | [SC-VLA](./paper-rcl-2602-21633-self-correcting-vla-online-action-refinement-via.md)：残差 SAC 在线细化动作 |

## 结论

**Reuse Before You Retrieve 在本库中作为 arXiv:2608.17484 的 canonical 详情节点；部署与复现前请对照原文 PDF/HTML 与作者发布资源。**

1. **canonical 唯一性** — 全库仅此一页绑定 arXiv:2608.17484。
2. **读法** — 先读公众号策展摘要，再读 arXiv 方法与实验节。
3. **开源** — 待核实（截至 2026-09-29）。
4. **安全/评测类**（若适用）— 勿把任务成功率等同于安全或授权跟随。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [VLA](../methods/vla.md)
- [Manipulation](../tasks/manipulation.md)
- [一周 VLA 趋势地图（2026.08.17）](../overview/vla-weekly-trends-2026-08-17-part1-technology-map.md)

## 参考来源

- [reuse_before_you_retrieve_tta_vla_arxiv_2608_17484.md](../../sources/papers/reuse_before_you_retrieve_tta_vla_arxiv_2608_17484.md)
- [多模空间周报归档](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-17_part1.md)
- arXiv：<https://arxiv.org/abs/2608.17484>

## 推荐继续阅读

- [arXiv 摘要页](https://arxiv.org/abs/2608.17484)
