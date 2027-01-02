---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2509.06266"
venue: "ICLR 2026"
summary: "Proposes the Ego3D-Bench spatial reasoning benchmark (8,600+ QA pairs), and the Ego3D-VLM post-training framework"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2509_06266_spatial-reasoning-with-vision-language-m.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
  - ../../sources/papers/sa-2509-06266-spatial-reasoning-with-vision-language-models-in_arxiv_2509_06266.md
  - ../../sources/repos/vbdi-ego3d-bench.md
  - ../../sources/sites/sa-2509-06266-spatial-reasoning-with-vision-language-models-in-project.md
original:
  - ../../sources/papers/sa-2509-06266-spatial-reasoning-with-vision-language-models-in_arxiv_2509_06266.md
authors:
  - "Mohsen Gholami"
  - "Ahmad Rezaei"
  - "Zhou Weimin"
  - "Sitong Mao"
  - "Shunbo Zhou"
  - "Yong Zhang"
  - "Mohammad Akbari"
institutions: [huawei]
---

# Spatial Reasoning with Vision-Language Models in Ego-Centric Multi-View Scenes

**Spatial Reasoning with Vision-Language Models in Ego-Centric Multi-View Scenes** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 193/249** 篇，分组 **Advanced Reasoning & Cutting-edge Advances**。

> 署名核对（2027-01-02）：[arXiv:2509.06266v2 作者元数据](https://arxiv.org/abs/2509.06266v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2509.06266v2) 中明确匹配的已注册机构：Huawei。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Proposes the Ego3D-Bench spatial reasoning benchmark (8,600+ QA pairs), and the Ego3D-VLM post-training framework

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Proposes the Ego3D-Bench spatial reasoning benchmark (8,600+ QA pairs), and the Ego3D-VLM post-training framework
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["多视角图像 + 自然语言问题"] --> B["REC 模型检测问题中提到的物体<br/>每个视角输出 2D 框与指代表达"]
    A --> C["度量深度估计器<br/>每个视角稠密深度图"]
    B --> D["取 2D 框中心, 读取深度, 用相机内参反投影到相机坐标系"]
    C --> D
    D --> E["外参变换到全局坐标系<br/>以前视相机为参考"]
    E --> F["关系尺度校正<br/>用常识高度的已知类别(如行人约 1.7 m)缩放 3D 点"]
    F --> G["认知地图生成器 Fcog<br/>输出文本认知地图 C"]
    G --> H["VLM 输入: 认知地图 C + 多视角图像 + 问题 q"]
    A --> H
    H --> I["回答 a"]
```

图依据：论文 §4（Ego3D-VLM）/ Fig. 4、Fig. 5；Ego3D-Bench 的构建（§3）不在图中。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 193/249 |
| 分组 | Advanced Reasoning & Cutting-edge Advances |
| 出处 | ICLR 2026 |
| 论文 | <https://arxiv.org/abs/2509.06266> |

## 核心机制（归纳）

Ego3DVLM 将深度、物体定位与相机位姿用于反投影，在统一坐标系汇总可供语言模型查询的空间状态。

## 评测与指标

表 4 的 InternVL3-8B 基线为 43.1% 与 27.2 m RMSE。直接提供框和深度为 51.6% 与 13.1 m，统一到同一坐标系的认知图为 60.1% 与 8.0 m。表 11 的同模型端到端时延为 5.2 s 对 8.6 s。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-ego-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

统一空间坐标后，比较和距离问题的表现提升。

- 复现实验时分别保留只加深度、加入框与统一坐标的设置。
- 对数字题和多选题分别记录解析结果。
- 报告坐标恢复的额外耗时和误差。

## 原文核对

通读正文第 1–6 节、表 1–13 与附录 A.1–A.10。

[论文 PDF](https://arxiv.org/pdf/2509.06266v2) · [原文归档](../../sources/papers/sa-2509-06266-spatial-reasoning-with-vision-language-models-in_arxiv_2509_06266.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as internvl3_ego3dvlm.sh
  participant E as 模型评测脚本
  participant D as 深度估计与 unproject
  participant V as InternVL3
  participant G as eval_logs
  S->>E: 传入 VLM、定位模型和深度模型路径
  E->>D: 结合深度与相机参照推回世界点
  D->>E: 返回空间坐标并组装问题上下文
  E->>V: 生成带答案字段的回答
  V->>E: 返回文本并记录到日志
  E->>G: 按多选或数值题分别评分
```

图对应公开的 InternVL3-8B 评测。深度估计和相机参数用于反投影，日志评分对多选和数值题使用不同解析。

> 核对依据（2026-12-09）：[`vbdi/Ego3D-Bench@1c6342d9`](https://github.com/vbdi/Ego3D-Bench/tree/1c6342d91feda6f734f393d88dd9291acf4be632) · [`README.md`](https://github.com/vbdi/Ego3D-Bench/blob/1c6342d91feda6f734f393d88dd9291acf4be632/README.md)、[`scripts/internvl3_ego3dvlm.sh`](https://github.com/vbdi/Ego3D-Bench/blob/1c6342d91feda6f734f393d88dd9291acf4be632/scripts/internvl3_ego3dvlm.sh)、[`models/internvl3_ego3dvlm.py`](https://github.com/vbdi/Ego3D-Bench/blob/1c6342d91feda6f734f393d88dd9291acf4be632/models/internvl3_ego3dvlm.py)、[`utils/eval.py`](https://github.com/vbdi/Ego3D-Bench/blob/1c6342d91feda6f734f393d88dd9291acf4be632/utils/eval.py)。

## 工程实践

固定多视角相机参考、深度模型和题型，分别报告选择题、绝对距离误差及推理时间。

## 常见误区与局限

坐标反投影需要深度和相机参数。遮挡、深度噪声或跨帧坐标偏差会直接传到距离答案。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2509-06266-spatial-reasoning-with-vision-language-models-in_arxiv_2509_06266.md)
- [官方源码及版本](../../sources/repos/vbdi-ego3d-bench.md)
- [官方项目页核对](../../sources/sites/sa-2509-06266-spatial-reasoning-with-vision-language-models-in-project.md)
- [`sources/papers/sun_awesome_ego_2509_06266_spatial-reasoning-with-vision-language-m.md`](../../sources/papers/sun_awesome_ego_2509_06266_spatial-reasoning-with-vision-language-m.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2509.06266>
- [arXiv PDF](https://arxiv.org/pdf/2509.06266)：已通读方法部分（实验与附录以略读为准）：§3（Ego3D-Bench 构建与任务）、§4（Ego3D-VLM），§5 实验设定与结果略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2509.06266)
