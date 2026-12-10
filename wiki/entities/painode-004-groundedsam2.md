---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/idea-research/grounded-sam-2
summary: "For robotics."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_004_grounded-sam-2.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_004_grounded-sam-2.md
---

# Grounded SAM 2

**Grounded SAM 2** 收录于 awesome-physical-ai（aichr）**第 004/384** 条，分组 **3D Computer Vision**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

For robotics.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- For robotics.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 004/384 |
| 分组 | 3D Computer Vision |
| 来源清单 | aichr |
| 主链接 | <https://github.com/IDEA-Research/Grounded-SAM-2> |
| 代码/仓库 | <https://github.com/idea-research/grounded-sam-2> |

## 核心原理

For robotics.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **3D Computer Vision**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

```mermaid
flowchart LR
    List["awesome-physical-ai 清单 (aichr 004/384 / 3D Computer Vision)"] --> Index["本页角色: Grounded SAM 2 清单索引 (面向机器人)"]
    Index --> Repo["官方仓库入口 (IDEA-Research/Grounded-SAM-2)"]
    Repo --> Verify["核对机制细节、API 与版本"]
```

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/IDEA-Research/Grounded-SAM-2> |
| 代码/仓库 | <https://github.com/idea-research/grounded-sam-2> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

依据 `IDEA-Research/Grounded-SAM-2` `grounded_sam2_local_demo.py`，展示文本提示触发 Grounding DINO 检测框再送入 SAM 2.1 生成实例掩码的组合流。

```mermaid
sequenceDiagram
  autonumber
  participant Script as "grounded_sam2_local_demo.py"
  participant GDINO as "groundingdino.load_model & predict"
  participant SAM2 as "build_sam2 & SAM2ImagePredictor"
  participant Out as "supervision标注图 & JSON结果"
  Script->>SAM2: 加载 sam2.1_hiera_large.pt 构建图像分割预测器
  Script->>GDINO: 加载 GroundingDINO_SwinT_OGC 并按 TEXT_PROMPT 检测
  GDINO-->>Script: 输出归一化 bbox 与 logits (按阈值过滤)
  Script->>SAM2: set_image() 并以检测框作为 box_prompt 调用 predict()
  SAM2-->>Out: 输出 RLE 掩码、可视化渲染图与 JSON 检测结果
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [目标检测（Object Detection）](../methods/object-detection.md)：结合开放词汇文本提示检测与像素级分割跟踪，定位机器人操作与交互中的目标物体。
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：为机器人视觉感知提供按语言指代分割并跨帧跟踪任意物体的端到端能力。

## 参考来源

- [`sources/repos/pai_awesome_resource_004_grounded-sam-2.md`](../../sources/repos/pai_awesome_resource_004_grounded-sam-2.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/IDEA-Research/Grounded-SAM-2>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/IDEA-Research/Grounded-SAM-2)
