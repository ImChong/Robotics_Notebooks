---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2607.02921"
venue: "arXiv 2026"
summary: "Introduces R3D-Bench with 3,033 quantitative spatial reasoning questions across 15 types built on Aria Digital Twin. Proposes R3D model-agnostic spatial tool-calling framework achieving 73.5% mean relative accuracy"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2607_02921_r3d-quantitative-3d-spatial-reasoning-fo.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
  - ../../sources/papers/sa-2607-02921-r3d-quantitative-3d-spatial-reasoning-for-egocen_arxiv_2607_02921.md
  - ../../sources/repos/facebookresearch-r3d.md
original:
  - ../../sources/papers/sa-2607-02921-r3d-quantitative-3d-spatial-reasoning-for-egocen_arxiv_2607_02921.md
authors:
  - "Maxwell Horton"
  - "Wei Lu"
  - "Quan Tran"
  - "Yury Astashonok"
  - "Kirmani Ahmed"
  - "Babak Damavandi"
  - "Anuj Kumar"
  - "Xiao Zhang"
  - "Seungwhan Moon"
institutions: [meta]
---

# R3D

**R3D: Quantitative 3D Spatial Reasoning for Egocentric Wearables** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 216/249** 篇，分组 **Human Pose & Mesh Recovery**。

> 署名核对（2027-01-02）：[arXiv:2607.02921v2 作者元数据](https://arxiv.org/abs/2607.02921v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2607.02921v2) 中明确匹配的已注册机构：Meta Reality Labs。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Introduces R3D-Bench with 3,033 quantitative spatial reasoning questions across 15 types built on Aria Digital Twin. Proposes R3D model-agnostic spatial tool-calling framework achieving 73.5% mean relative accuracy

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Introduces R3D-Bench with 3,033 quantitative spatial reasoning questions across 15 types built on Aria Digital Twin. Proposes R3D model-agnostic spatial tool-calling framework achieving 73.5% mean relative accuracy
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
  IN["输入：egocentric RGB-D 视频 + 相机位姿 + 问题"] --> SEG["场景构建：SAM3 对每个物体做 mask 跟踪"]
  SEG --> LIFT["用深度与位姿把各帧 mask 内像素提升到 3D<br/>得到物体点云"]
  LIFT --> F1["过滤 1：投票<br/>丢弃出现在少于 50% 帧 mask 中的点"]
  F1 --> F2["过滤 2：KNN 离群点移除 (k=6)"]
  F2 --> PC["每个物体的点云（场景）"]
  PC --> BB["bounding box 表示<br/>重力对齐，水平朝向由 XZ 平面 2D PCA 确定<br/>（距离 / 位置 / 尺寸）"]
  PC --> MESH["网格表示（体积类问题）<br/>SAM3D 由首个 SAM3 分割估计网格 → 按尺度因子缩放到场景度量<br/>→ 体素 cavity 检测得到功能体积"]
  BB --> TOOLS["8 个可组合空间工具<br/>list_objects / get_object_ids / get_distance / get_position<br/>get_object_size / get_object_volume / get_distance_from_me / get_my_position"]
  MESH --> TOOLS
  Q["问题"] --> LLM["tool-calling LLM（如 Qwen3-VL 235B，无需训练）<br/>多步调用工具，先用 ID 解析物体"]
  TOOLS <--> LLM
  LLM --> ANS["输出答案"]
```

图依据：论文 §4.1 Scene Construction、§4.2 Multi-Step Tool Calling / Fig.1（图示仅覆盖 R3D 方法；R3D-Bench 基准构建见 §3，未入图）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 216/249 |
| 分组 | Human Pose & Mesh Recovery |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2607.02921> |

## 核心机制（归纳）

R3D 将 RGB-D 和相机位姿融合成度量场景，通过七个接口向语言模型提供对象位置、距离和容积。

## 评测与指标

R3D-Bench 以 57 段 ADT 视频构建 15 类 2,950 道题。SAM3 跟踪和深度反投影构造目标，再用定标 SAM3D 网格测功能容量。表 2 35B 方案综合 55.6%，CuTR+Tools 同模型 47.7%。表 17 以网格替换盒体时，容积题均分由 8.8% 升至 30.1%。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-ego-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

对照实验显示跟踪丢失和几何测量误差比语言推理更常见。

- 先核查 SAM3 对问题所涉目标的覆盖率。
- 将包围盒距离和网格功能容积分开校验。
- 保留解析失败与预处理耗时口径。

## 原文核对

通读第 1–7 节、表 1–3 与附录 A–K，核对距离与容量单位、场景重建、错误明细和对照评估。

[论文 PDF](https://arxiv.org/pdf/2607.02921v2) · [原文归档](../../sources/papers/sa-2607-02921-r3d-quantitative-3d-spatial-reasoning-for-egocen_arxiv_2607_02921.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as run_eval_8b_full.sh
  participant R as generate_responses
  participant M as 评测模型与场景工具
  participant F as 回答结果
  participant G as generate_scores
  S->>R: 加载问题、场景版本和模型配置
  R->>M: 按问题生成回答和工具轨迹
  M->>R: 返回生成文本
  R->>F: 写出模型回答
  S->>G: 基于回答路径发起打分
  F->>G: 读取回答并与标注比较
```

图对应使用场景表示的 Qwen3-VL-8B 评测入口。回答和评分是两个独立步骤。

> 核对依据（2026-12-09）：[`facebookresearch/r3d@05943d77`](https://github.com/facebookresearch/r3d/tree/05943d7708e9e7d734c588cf5db3587c790c7aa4) · [`README.md`](https://github.com/facebookresearch/r3d/blob/05943d7708e9e7d734c588cf5db3587c790c7aa4/README.md)、[`scripts/run_eval_8b_full.sh`](https://github.com/facebookresearch/r3d/blob/05943d7708e9e7d734c588cf5db3587c790c7aa4/scripts/run_eval_8b_full.sh)、[`r3d/pipeline/scripts/generate_responses.py`](https://github.com/facebookresearch/r3d/blob/05943d7708e9e7d734c588cf5db3587c790c7aa4/r3d/pipeline/scripts/generate_responses.py)、[`r3d/pipeline/scripts/generate_scores.py`](https://github.com/facebookresearch/r3d/blob/05943d7708e9e7d734c588cf5db3587c790c7aa4/r3d/pipeline/scripts/generate_scores.py)。

## 工程实践

需要已标定深度与 6-DoF 位姿。表 3 的缺目标占错误 66.6%–73.2%，排障应先检查目标跟踪覆盖，再分析测量、工具调用与推理。表 6 区分可预处理耗时和模型响应耗时。

## 常见误区与局限

57 段视频来自同一个 ADT 公寓，R3D 依赖已标定深度、相机位姿和对象跟踪。系统在未见空间或漏跟踪目标上的成绩需单独验证。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2607-02921-r3d-quantitative-3d-spatial-reasoning-for-egocen_arxiv_2607_02921.md)
- [官方源码及版本](../../sources/repos/facebookresearch-r3d.md)
- [`sources/papers/sun_awesome_ego_2607_02921_r3d-quantitative-3d-spatial-reasoning-fo.md`](../../sources/papers/sun_awesome_ego_2607_02921_r3d-quantitative-3d-spatial-reasoning-fo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2607.02921>
- [arXiv PDF](https://arxiv.org/pdf/2607.02921)：已通读方法部分（实验与附录以略读为准）：摘要、§4 R3D（4.1–4.2）、§5 主结果部分略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2607.02921)
