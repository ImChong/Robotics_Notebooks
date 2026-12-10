---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/isl-org/midas
summary: "Monocular depth estimation."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_005_midas.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_005_midas.md
---

# MiDaS

**MiDaS** 收录于 awesome-physical-ai（aichr）**第 005/384** 条，分组 **3D Computer Vision**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Monocular depth estimation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Monocular depth estimation.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 005/384 |
| 分组 | 3D Computer Vision |
| 来源清单 | aichr |
| 主链接 | <https://github.com/isl-org/MiDaS> |
| 代码/仓库 | <https://github.com/isl-org/midas> |

## 核心原理

Monocular depth estimation.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **3D Computer Vision**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

```mermaid
flowchart LR
    List["awesome-physical-ai 清单 (aichr 005/384 / 3D Computer Vision)"] --> Index["本页角色: MiDaS 清单索引 (单目深度估计)"]
    Index --> Repo["官方仓库入口 (isl-org/MiDaS)"]
    Repo --> Verify["核对机制细节、API 与官方文档"]
```

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/isl-org/MiDaS> |
| 代码/仓库 | <https://github.com/isl-org/midas> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

依据 `isl-org/MiDaS` `run.py` 与 `midas/model_loader.py`，展示权重选择、多模型统一预处理及相对逆深度推理流程。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "run.py"
  participant Loader as "midas.model_loader.load_model"
  participant Proc as "process() 预处理与前向推理"
  participant Out as "相对深度输出 (PFM/PNG)"
  CLI->>Loader: 按 model_type 加载权重与对应 Transform (DPT/Swin2/Beit/v21)
  loop 图像目录或 VideoStream 帧
    CLI->>Proc: 执行 transform 并送入 Torch/OpenVINO 推理
    Proc-->>Out: 插值恢复 target_size 后保存深度图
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
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：将多数据集混合训练的单目相对深度估计能力接入机器人基础视觉几何感知流程。
- [Visual 3D Reconstruction · 视觉三维重建流程](../methods/visual-3d-reconstruction.md)：为单目相机视角下的三维空间结构恢复与场景几何感知提供初步相对深度先验。

## 参考来源

- [`sources/repos/pai_awesome_resource_005_midas.md`](../../sources/repos/pai_awesome_resource_005_midas.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/isl-org/MiDaS>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/isl-org/MiDaS)
