---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2027-01-02
arxiv: "1812.07252"
summary: "RCAN 从随机外观学习重建同一模拟场景的标准外观，并预测深度和分割等辅助目标；部署时真实 RGB 先经过标准化，再进入抓取策略。方向与 SimGAN 精炼合成图像不同。"
related:
  - ../methods/domain-adaptation-for-sim2real.md
  - ../methods/sim2real-transfer-workflow.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/primary_pai_1812_07252.md
  - ../../sources/papers/pai_awesome_1812_07252_sim-to-real-via-sim-to-sim-koos-et-a.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_1812_07252.md
authors:
  - "Stephen James"
  - "Paul Wohlhart"
  - "Mrinal Kalakrishnan"
  - "Dmitry Kalashnikov"
  - "Alex Irpan"
  - "Julian Ibarz"
  - "Sergey Levine"
  - "Raia Hadsell"
  - "Konstantinos Bousmalis"
---

# Sim-to-Real via Sim-to-Sim: Data-efficient Robotic Grasping via Randomized-to-Canonical Adaptation Networks · RCAN：把随机化图像映射到标准仿真外观

> 署名核对（2027-01-02）：[arXiv:1812.07252v3 作者元数据](https://arxiv.org/abs/1812.07252v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RCAN 从随机外观学习重建同一模拟场景的标准外观，并预测深度和分割等辅助目标；部署时真实 RGB 先经过标准化，再进入抓取策略。方向与 SimGAN 精炼合成图像不同。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| RCAN | Randomized-to-Canonical Adaptation Networks，随机视图到标准视图的适配网络 |
| QT-Opt | 连续动作 Q 学习，在动作空间优化 Q 值 |

## 为什么重要

与其生成尽可能逼真的训练画面，也可以使部署观测更接近策略熟悉的标准世界。

## 流程总览

```mermaid
flowchart LR
    A["QT-Opt 仿真训练轨迹<br/>(Bullet, Kuka IIWA, 托盘+物体)"] --> B["每个时间步冻结场景"]
    B --> C["施加随机化<br/>纹理 / 光照 / 臂与托盘尺寸位置"]
    B --> D["重置为 canonical 场景<br/>统一颜色, 固定光源"]
    C --> E["随机化 RGB 图 xs"]
    D --> F["canonical RGB xc + 分割 mc + 深度 dc"]
    E --> G["RCAN 生成器 G (cGAN)"]
    G --> H["xa / ma / da"]
    F --> I["等价损失 MPSE + L2 辅助损失"]
    H --> I
    H --> J["判别器 D (GAN 损失)"]
    F --> J
    I --> G
    J --> G
    K["真机图像 xt"] --> L["训练后的 G"]
    G -.训练完成.-> L
    L --> M["xa 与 xt 通道拼接"]
    K --> M
    M --> N["QT-Opt Q 网络 + CEM 选动作<br/>(仅在仿真中训练)"]
    N --> O["真机抓取"]
```

图依据：§III–V、图 2、表 I 与训练细节。这是论文方法图，不是源码运行时序图。

## 评测与指标

表 I 的零真实训练抓取结果为 70%，直接用标准图训练约 21%，直接域随机化为 33%–37%；加 5,000 次真实抓取训练后为 91%。零真实训练不等于没有做真实评测。

## 工程实践

在同一批物体、同样抓取尝试数下报告原图、直接域随机化和标准化三个对照。单测标准化是否擦除细物或改变抓取接触边缘。

## 局限与复现状态

论文针对抓取而非通用操作；QT-Opt 的公开线索不等于 RCAN 整套训练与真机代码。

## 与其他工作对比

与同一仿真器内随机化不同，本文显式检查跨模拟器迁移，再验证真机。

## 结论

仿真器间一致可排查部分模型假设，不能替代实机结果。

## 关联页面

- [Sim-to-Real Domain Adaptation · Sim2Real 域适应](../methods/domain-adaptation-for-sim2real.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Locomotion](../tasks/locomotion.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/1812.07252v3)
- [原文核对记录](../../sources/papers/primary_pai_1812_07252.md)
- [pai_awesome_1812_07252_sim-to-real-via-sim-to-sim-koos-et-a.md](../../sources/papers/pai_awesome_1812_07252_sim-to-real-via-sim-to-sim-koos-et-a.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/1812.07252v3)
- [Sim-to-Real Domain Adaptation · Sim2Real 域适应](../methods/domain-adaptation-for-sim2real.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
