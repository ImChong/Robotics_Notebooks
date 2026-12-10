---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, method]
status: complete
updated: 2026-09-20
code: https://github.com/nvlabs/contact_graspnet
summary: "Grasp pose generation directly from partial point clouds."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/repos/pai_awesome_method_214_contact-graspnet.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_method_214_contact-graspnet.md
---

# Contact-GraspNet

**Contact-GraspNet** 收录于 awesome-physical-ai（natnew）**第 214/384** 条，分组 **Manipulation**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Grasp pose generation directly from partial point clouds.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| IL | Imitation Learning | 操作方法主线 |
| VLA | Vision-Language-Action | 语言条件操作 |

## 为什么重要

- Grasp pose generation directly from partial point clouds.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 214/384 |
| 分组 | Manipulation |
| 来源清单 | natnew |
| 主链接 | <https://github.com/NVlabs/contact_graspnet> |
| 代码/仓库 | <https://github.com/nvlabs/contact_graspnet> |

## 核心原理

Grasp pose generation directly from partial point clouds.

该条目在 Physical AI 清单中的角色是 **method**，分组 **Manipulation**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/NVlabs/contact_graspnet> |
| 代码/仓库 | <https://github.com/nvlabs/contact_graspnet> |
| 开源核查 | 已检出 `nvlabs/contact_graspnet @ 7217060` 核对 `README.md` 与 `contact_graspnet/inference.py` |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

以下对齐 `nvlabs/contact_graspnet @ 7217060` 中 `contact_graspnet/inference.py`（`inference()`）的 6-DoF 抓取预测流程：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as inference.py (inference)
    participant Data as data.py (load_available_input_data)
    participant Est as GraspEstimator (contact_grasp_estimator.py)
    participant TF as TensorFlow Session

    CLI->>Est: 构建网络 build_network() 并加载 checkpoint (load_weights)
    loop 遍历 input_paths 测试样本
        CLI->>Data: 加载深度图/点云、相机内参 K 与 segmap
        opt 无预生成完整点云
            CLI->>Est: extract_point_clouds(depth, K, segmap, z_range)
        end
        CLI->>Est: predict_scene_grasps(sess, pc_full, pc_segments, local_regions)
        Est->>TF: 前向预测接触点置信度与 6-DoF 夹爪姿态
        TF-->>CLI: pred_grasps_cam, scores, contact_pts
    end
    CLI->>CLI: 保存 results/ 并可选 visualize_grasps
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (natnew 214/384)"] --> GRP["Manipulation (method)"]
    GRP --> ENT["Contact-GraspNet"]
    PC["局部点云输入 (Partial Point Clouds)"] --> GEN["直接抓取位姿生成 (Grasp Pose Generation)"]
    ENT --> GEN
    GEN --> SYS["站内关联主题 (IL / VLA / Manipulation)"]
    ENT -.->|"核对官方仓库"| REPO["GitHub (NVlabs/contact_graspnet)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人操作](../tasks/manipulation.md)：对照抓取与物体操作任务。
- [抓取位姿估计](../methods/grasp-pose-estimation.md)：对照抓取几何与位姿选择。

## 参考来源

- [`sources/repos/pai_awesome_method_214_contact-graspnet.md`](../../sources/repos/pai_awesome_method_214_contact-graspnet.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/NVlabs/contact_graspnet>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/NVlabs/contact_graspnet)
