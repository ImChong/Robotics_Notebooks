---
type: entity
tags: [paper, vla, 3d, manipulation, shanghai-ai-lab]
status: complete
updated: 2026-09-20
arxiv: "2501.15830"
code: https://github.com/SpatialVLA/SpatialVLA
related:
  - ./paper-sa-2403-09631-3d-vla-a-3d-vision-language-action-generative-wo.md
  - ./paper-openvla.md
sources:
  - ../../sources/papers/spatialvla_arxiv_2501_15830.md
  - ../../sources/blogs/wechat_lumina_vla_survey_part1_2026-09-20.md
original: ../../sources/papers/spatialvla_arxiv_2501_15830.md
summary: "SpatialVLA（arXiv:2501.15830）：3D 对齐 VLA；SpatialVLA/SpatialVLA 已开源。"
---

# SpatialVLA

**SpatialVLA**（[arXiv:2501.15830](https://arxiv.org/abs/2501.15830)，[代码](https://github.com/SpatialVLA/SpatialVLA)）收录于 Lumina [Embodied-AI-Guide 微信专辑](../../wiki/overview/embodied-ai-guide-wechat-album-curator.md)。本页为独立详情节点；实验数字以原文为准。

## 一句话定义

**把 3D 空间结构写进 VLA 对齐。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| LLM | Large Language Model | 大语言模型 |
| IL | Imitation Learning | 模仿学习 |
| BC | Behavior Cloning | 行为克隆 |

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 上海人工智能实验室（Shanghai AI Lab） |
| **arXiv** | [2501.15830](https://arxiv.org/abs/2501.15830) |
| **开源** | **已开源** |

## 为什么重要

针对通用 VLA 缺乏显式 3D 空间表征、难以跨不同相机视角和机器人本体泛化的问题，SpatialVLA 在 110 万条真实机器人轨迹上引入 Ego3D 位置编码与自适应动作网格，验证了空间对齐对零样本及微调迁移的价值。

## 核心原理

- **Ego3D 位置编码：** 将估算深度投影至相机 3D 坐标系并叠加至视觉特征，赋予多模态骨干空间距离与视角几何感知能力。
- **Adaptive Action Grids：** 基于历史轨迹分布构建自适应空间动作离散网格，替代固定均匀离散化，提升连续动作回归与新本体的分辨率匹配。

## 工程实践

- 官方仓库 `SpatialVLA/SpatialVLA` 提供基于 Hugging Face Transformers / OXE RLDS 的训练、微调与真机/SimplerEnv 评测脚本。

## 局限与风险

- 动作空间依赖网格离散化粒度设置，极端高精度接触插装及跨异构执行器形态迁移时仍需针对性微调并校对坐标约定。

## 实验与评测

- **本页为索引级节点**（Lumina Embodied-AI-Guide 微信专辑）：正文固化定位与开源边界，**未转存原文实验表**。
- **回原文须核对的证据**：本页结论已点明「Adaptive Action Grid 是关键」——回原文须核对该动作离散化方式的消融（换成固定网格或连续回归后的掉点）；官方仓已开源，可自行复跑。
- **读法：** 先对齐本体、任务集与成功判定，再读任何数字；勿把专辑摘要当实验结论。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **对照工作** | 与非 3D 对齐的 VLA 对照：本文用空间对齐的自适应动作网格换取跨本体、跨相机外参的迁移性 |
| **横比口径** | 动作网格粒度决定精度上限；跨论文比成功率前须先对齐动作空间定义，否则比的是离散化而非策略。 |
| **开源状态** | **已开源** — 复现前以项目页 / 官方仓实际链接为准 |

## 结论

SpatialVLA 代表 3D-aware VLA。

- Adaptive Action Grid 是关键
- 官方仓库可复现

## 源码运行时序图

官方仓库提供训练/推理入口；节点对齐 README。

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant Repo as 官方仓库
    participant Policy as 策略
    participant Env as 仿真/真机
    Dev->>Repo: clone + 依赖
    Dev->>Policy: 加载权重
    loop 控制环
        Env->>Policy: 观测
        Policy->>Env: 动作
    end
```

## 关联页面

- [paper-sa-2403-09631-3d-vla-a-3d-vision-language-action-generative-wo](./paper-sa-2403-09631-3d-vla-a-3d-vision-language-action-generative-wo.md)
- [paper-openvla](./paper-openvla.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)：SpatialVLA 是面向 3D 空间对齐的 VLA 策略，通过 Adaptive Action Grid 编码空间动作以提升跨本体与视角迁移性。
- [Manipulation](../tasks/manipulation.md)：该工作将三维空间结构融入视觉–语言–动作对齐，应用于跨本体与跨相机外参的机器人操作任务。

## 参考来源

- [wechat_lumina_vla_survey_part1_2026-09-20.md](../../sources/blogs/wechat_lumina_vla_survey_part1_2026-09-20.md)

## 推荐继续阅读

- [arXiv:2501.15830](https://arxiv.org/abs/2501.15830)
