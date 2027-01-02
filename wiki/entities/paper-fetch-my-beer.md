---
type: entity
tags:
  - paper
  - manipulation
  - liquid-transport
  - hierarchical-policy
  - diffusion
  - sim2real
status: complete
updated: 2027-01-02
arxiv: "2609.18119"
related:
  - ../tasks/manipulation.md
  - ../concepts/sim2real.md
  - ../methods/imitation-learning.md
  - ./paper-dreaming-sound-of-contact.md
  - ../overview/constraint-control-11-papers-technology-map.md
original:
  - ../../sources/papers/fetch-my-beer_arxiv_2609_18119.md
sources:
  - ../../sources/papers/fetch-my-beer_arxiv_2609_18119.md
  - ../../sources/sites/fetch-my-beer.md
  - ../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md
summary: "Fetch My Beer（arXiv:2609.18119）：流体仿真筛选稳定轨迹 + VLM 过滤不稳定姿态；高层语言视觉给 SE(3) 目标，潜扩散控制器生成平滑动作块；仅合成示范零样本 sim-to-real 液体运输。"
authors:
  - "Yingyue Li"
  - "Chenyangguang Zhang"
  - "Ruida Zhang"
  - "Bowen Fu"
  - "Guangyao Zhai"
  - "Xiangyang Ji"
---

# Fetch My Beer：面向平滑抓放的合成到真实分层策略（arXiv:2609.18119）

**Fetch My Beer**（*Fetch My Beer: Synthetic-to-real Hierarchical Policy for Smooth Pick-and-place*，[arXiv:2609.18119](https://arxiv.org/abs/2609.18119)，[项目页](https://fetch-my-beer.github.io/)）来自 [具身智能小站 11 篇盘点](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)（2026-09-20）。

> 署名核对（2027-01-02）：[arXiv:2609.18119v1 作者元数据](https://arxiv.org/abs/2609.18119v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**流体仿真筛选稳定轨迹 + VLM 过滤不稳定姿态；高层语言视觉给 SE(3) 目标，潜扩散控制器生成平滑动作块；仅合成示范零样本 sim-to-real 液体运输。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SE(3) | Special Euclidean Group | 刚体位姿空间 |
| VLM | Vision-Language Model | 视觉–语言模型筛选姿态 |
| RA-L | IEEE Robotics and Automation Letters | 发表期刊 |
| Sim2Real | Simulation to Real | 合成到真机迁移 |

## 为什么重要

- 装满液体的容器即使抓取成功，急停/转向仍可能洒出；需轨迹级动态稳定而非仅到达目标。
- 论文指向项目页和配套演示；本次未能核实作者正式公开了可运行代码、完整示范或策略权重。
- 与 [11 篇技术地图](../overview/constraint-control-11-papers-technology-map.md) 中同类工作可横向对照。

## 流程总览

```mermaid
flowchart TD
    subgraph DATA["合成数据管线 (Isaac Sim)"]
        A["采样物体与场景"] --> B["AnyGrasp 生成 6-DoF 抓取候选"]
        B --> C["渲染抓取投影图, Qwen3-VL 打分并给理由<br/>过滤不可行抓取, 按置信度排序"]
        C --> D["cuRobo 规划 grasp-to-place 平滑轨迹<br/>(IK / 避碰 / 轨迹代价)"]
        D --> E["规则筛选: 杯体偏离竖直 > 15° 则剔除"]
        E --> F["PBD 流体仿真验证<br/>剔除晃动 / 溢出轨迹"]
        F --> G["通过者存为演示, 并记录抓取/放置关键位姿"]
    end
    G --> H
    subgraph POLICY["分层策略"]
        H["高层: RVT-2<br/>语言 + 多视角 RGB-D → 关键帧 SE(3) 子目标 P_goal"]
        H --> I["低层: 潜空间扩散策略 (1D U-Net, DDPM)<br/>条件: RGB 历史 + 本体历史 + P_goal"]
        I --> J["潜动作序列 z0"]
        J --> K["动作 VAE 解码器 (MLP) → 稠密动作 chunk"]
        K --> L["ACT 式时间集成 → 平滑高频执行"]
    end
    G -.-> M["动作自编码器预训练 (重构 + KL)"] -.-> K
```

图依据：论文 §III-A–C / Fig. 2、§IV-A–B / Fig. 3

## 核心原理

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.18119](https://arxiv.org/abs/2609.18119) |
| **开源** | 未核实可运行实现 |
| **要点** | 合成抓取+流体仿真验证 → 分层：高层 SE(3) 目标 + 潜空间扩散密集动作块；强调 motion smoothness。 |
| **文内指标** | 液体 pick-and-place；相对此前 SOTA 操作策略在运输平滑度与动态稳定性上更优（项目页/RA-L 2026）。 |

## 源码运行时序图

**不适用。** 论文指向项目页和配套演示；本次未能核实作者正式公开了可运行代码、完整示范或策略权重。


## 实验与评测

- §V-A、表 I：仿真成功需要完成抓取和放置，且流体粒子损失低于 5%；姿态误差、峰值倾角和平方 jerk 指标只统计成功试次。域内 RVT-2 + LDP 为 80.23%，同高层的 RVT-2 + DP 为 69.74%；物体与场景同时留出时为 70.08% 对 48.42%。
- §V-C、表 II：KUKA LBR iiwa 14 R820 搭配 Robotiq 2F-140 与两台 ZED 2i，每个策略执行 30 次；合成训练的 LDP 22/30（73.33%），同高层 DP 15/30（50.00%），全量数据微调的 π0.5 为 11/30（36.67%）。少量数据 π0.5 因初步执行不稳未参加真机正式对照；真机结果不要解读成已逐粒计量溢液。
- §V-D、表 III：物体+场景留出的仿真成功率为 70.08%；移除倾角筛选与流体验证降到 54.02%，移除时间集成降到 18.37%。这些是各自的消融，而非可相加的效果。

## 对比

| 对照维度 | 本文方案（RVT-2 + 潜扩散 LDP） | 同条件对照基线 | 论文实测差异（§V） |
|---|---|---|---|
| **仿真域内 / 留出泛化（表 I）** | RVT-2 高层 SE(3) + 潜空间扩散（LDP） | 同高层 RVT-2 + 标准扩散策略（DP） | 域内 **80.23%** vs **69.74%**；物体与场景同时留出 **70.08%** vs **48.42%** |
| **真机 KUKA 液体搬运（表 II）** | 仅合成数据训练的 LDP | 同高层 DP / 全量数据微调 $\pi_{0.5}$ | 30 次试验 **22/30 (73.33%)** vs DP **15/30 (50.00%)**、$\pi_{0.5}$ **11/30 (36.67%)** |
| **数据筛选与平滑消融（表 III）** | 15° 倾角 + PBD 流体验证 + ACT 式时间集成 | 去掉倾角与流体验证 / 去掉时间集成 | 留出场景 **70.08%** → 去筛选 **54.02%** → 去时间集成 **18.37%** |

## 结论

**仅靠合成数据即可零样本迁移到真机液体搬运，关键在于用物理/几何筛选清洗示教轨迹，并用潜动作扩散配合时间集成保障执行平滑度。**

- 将高层 SE(3) 关键帧规划（RVT-2）与低层潜空间扩散动作块（LDP）解耦，在仿真留出场景与真机 KUKA 液体搬运上均显著优于标准 DP 与全量微调的 $\pi_{0.5}$。
- 消融表明时间集成对抑制高频抖动与晃动最为敏感（移除后成功率由 70.08% 跌至 18.37%），而 15° 倾角与 PBD 流体验证共同保证示教源头的动态可行性。
- 工程落地须注意 15° 只是合成筛选规则而非真机控制硬约束，且目前真机验证仅覆盖单一机械臂与液体杯搬运、未核实公开可运行代码。

## 工程实践

部署端按 §V-C 异步生成下一动作块，丢弃推理期间已过期动作，再融合重叠的未来动作。调试应各自记录过期动作比例、最大杯倾角与液体损失；任务成功、顺滑与不溢出不是同一指标。

## 局限

真机仅覆盖单一机械臂与液体杯搬运，每策略 30 次，不能据此声称对其他液体、容器与硬件也有效。15° 筛选是合成时的规则，不是硬件端的控制保证。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [sim2real](../concepts/sim2real.md)
- [imitation-learning](../methods/imitation-learning.md)
- [paper-dreaming-sound-of-contact](./paper-dreaming-sound-of-contact.md)

## 参考来源

- [fetch-my-beer_arxiv_2609_18119.md](../../sources/papers/fetch-my-beer_arxiv_2609_18119.md)
- [wechat_embodied_station_11_papers_constraint_control_2026-09-20.md](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)
- [arXiv:2609.18119](https://arxiv.org/abs/2609.18119)
- [arXiv PDF v1](https://arxiv.org/pdf/2609.18119v1)：已核对全文 §I–VI、图 1–4、表 I–III、式 (1)–(10)；该版 PDF 没有独立附录。


## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.18119)
- [项目页](https://fetch-my-beer.github.io/)

