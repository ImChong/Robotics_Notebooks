---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/liheyoung/depth-anything
summary: "Foundation model for depth estimation."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_003_depth-anything.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_003_depth-anything.md
---

# Depth Anything

**Depth Anything** 收录于 awesome-physical-ai（aichr）**第 003/384** 条，分组 **3D Computer Vision**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Foundation model for depth estimation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Foundation model for depth estimation.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 003/384 |
| 分组 | 3D Computer Vision |
| 来源清单 | aichr |
| 主链接 | <https://github.com/LiheYoung/Depth-Anything> |
| 代码/仓库 | <https://github.com/liheyoung/depth-anything> |

## 核心原理

Foundation model for depth estimation.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **3D Computer Vision**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

```mermaid
flowchart LR
    List["awesome-physical-ai 清单 (aichr 003/384 / 3D Computer Vision)"] --> Index["本页角色: Depth Anything 清单索引 (深度估计基础模型)"]
    Index --> Repo["官方仓库入口 (LiheYoung/Depth-Anything)"]
    Repo --> Verify["核对模型细节、API 与官方文档"]
```

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/LiheYoung/Depth-Anything> |
| 代码/仓库 | <https://github.com/liheyoung/depth-anything> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

依据 `LiheYoung/Depth-Anything` `run.py` 与 `depth_anything/dpt.py`，展示单目深度估计 CLI 从图像预处理到推理输出的调用流。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "run.py (--img-path --encoder)"
  participant Model as "DepthAnything.from_pretrained"
  participant Prep as "Resize / NormalizeImage / PrepareForNet"
  participant Out as "vis_depth/*.png"
  CLI->>Model: 加载 LiheYoung/depth_anything_{vits|vitb|vitl}14 至 CUDA/CPU
  loop 逐张图像读取 (cv2.imread)
    CLI->>Prep: 缩放 (518 等宽对齐) 与归一化输入张量
    Prep->>Model: 前向传播预测相对深度图
    Model-->>Out: 双线性插值回原分辨率并输出伪彩或灰度深度图
  end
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
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：作为通用单目深度估计基础模型，为机器人视觉感知管线提供稠密几何深度先验。
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：利用大规模无标注图像表征学习实现跨场景泛化的单目几何深度预测。

## 参考来源

- [`sources/repos/pai_awesome_resource_003_depth-anything.md`](../../sources/repos/pai_awesome_resource_003_depth-anything.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/LiheYoung/Depth-Anything>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/LiheYoung/Depth-Anything)
