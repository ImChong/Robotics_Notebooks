---
type: entity
project_id: holi-world
tags: [paper, spatial-intelligence, perception]
status: complete
updated: 2027-01-02
arxiv: "2610.26549"
project: "https://ropedia.github.io/holi-world/"
code: "https://github.com/Ropedia/holi-world"
related:
  - ./paper-ropedia-w0.md
  - ./paper-donic.md
original: ../../sources/papers/health-next200-102-holi-world.md
sources:
  - ../../sources/papers/health-next200-102-holi-world.md
  - ../../sources/papers/holi-world.md
  - ../../sources/sites/holi-world.md
  - ../../sources/repos/holi-world.md
summary: "将第一视角记录转换为静态三维对象、动态轨迹与时空推理监督。"
authors:
  - "Hao Li"
  - "Xiyuan Zheng"
  - "Yuanyuan Gao"
  - "Yalun Dai"
  - "Xinhao Ji"
  - "Xuan-Li Chen"
  - "Jing Zhao"
  - "Fangzhou Hong"
  - "Zhaoxi Chen"
  - "Ziwei Liu"
---

# Holi-World：从第一视角经验构建世界理解

## 流程总览

```mermaid
flowchart TD
    CAP["Eagle Capture Device：同步双目 RGB + IMU"] --> PREP
    subgraph FOUNDRY["HoliWorld-Foundry"]
        PREP["几何准备：视觉惯性 SLAM 得位姿与稀疏点 → Depth Anything 3 估深度 → 优化 3DGS 场景 G，动态区域用逐帧 DA3 深度补全"] --> VLM0["VLM 从关键帧提取类别 / 属性 / 运动与交互线索，把物体分流到静态或动态路径"]
        VLM0 --> ST
        VLM0 --> DY
        subgraph ST["静态物体感知"]
            S1["图像路径：Boxer 左右目 2D 检测抬升为 3D 框并跨帧关联<br/>点云路径：TR3D 检测重建点云"] --> S2["框合并 + 点支持度几何过滤，预选一个备选框"]
            S2 --> S3["VLM 验证：保留 / 修正几何 / 改标签 / 拒绝；拒绝则备选框重试一次"]
        end
        subgraph DY["动态物体感知"]
            D1["手部区域 + VLM 交互描述 → 跨片段身份关联"] --> D2["SAM 按身份选初始掩码并在片段内传播"]
            D2 --> D3["有效深度反投影到世界系 → 拟合逐帧 OBB → 按身份连接成 4D 轨迹"]
        end
        S3 --> U["统一世界表示 S(t)：观测、2D 框 / 掩码、G、P、静态 / 动态 3D 框、标签 / 身份 / 交互语义 / 证据链接"]
        D3 --> U
    end
    U --> DATA["HoliWorld-Data：grounding、caption、空间 / 时序 / 交互 QA（约 80K QA）"]
    DATA --> VL["训练 HoliWorld-VL"]
    HUM["人工标注留出录像 → HoliWorld-Bench"] -.-> U
    HUM -.-> VL
```

图依据：论文 §3.1–3.4 / Fig. 2–5。

> 署名核对（2027-01-02）：[arXiv:2610.26549v1 作者元数据](https://arxiv.org/abs/2610.26549v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

将第一视角记录转换为静态三维对象、动态轨迹与时空推理监督。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| QA | Question Answering | 问答监督 |
| VL | Vision-Language | 视觉语言模型 |
| AP | Average Precision | 目标检测指标 |

## 为什么重要

表 2 中动态追踪 HOTA 在 ADT 为 54.31%、在 HoliWorld-Bench 为 43.14%，采用 0.1 m 轨迹容差；不能直接比较未统一容差的数值。

## 核心原理

Foundry 结合静态场景感知和动态对象跟踪，生成关联几何、语义和交互历史的世界记录；Data 提供约 100 个场景和约 8 万条问答，VL-4B 学习时空推理，Bench 使用独立人工标注评估。

## 评测与结果

作者在 ScanNet 等数据集与自建基准评估静态检测、动态跟踪及推理；项目页报告 ScanNet AP50 0.55，需按对应评测协议解读。

## 结论

将第一视角记录转换为静态三维对象、动态轨迹与时空推理监督。

- 优先核对评测协议、输入条件与基线设置，再比较指标。
- 场景几何质量和感知误差会影响下游结果。
- 项目结果不能直接等同于真实机器人闭环任务表现。

## 源码运行时序图

不适用：官方仓库当前没有可运行的项目实现。

## 工程实践与局限

官方仓库 README 表明代码不计划开源；模型和数据列为待发布，仓库目前仅提供项目说明。

## 与其他工作对比

| 工作 | 场景表示 | 与 Holi-World 的差异 |
|------|----------|----------------------|
| [ConceptGraphs](./paper-conceptgraphs-open-vocabulary-3d-scene.md) | 开放词汇三维对象图 | ConceptGraphs 把 VLM 语义融入静态对象图供空间查询；Holi-World 在静态对象之外追加动态轨迹与交互历史，并据此生成时空问答监督训练 VL-4B |
| [SpatialLM](./cn-os-spatiallm.md) | 点云 → 结构化室内布局与 3D 框 | SpatialLM 输出静态布局且训练代码与合成数据公开；Holi-World 面向第一视角记录中的动态交互，代码不计划开源 |
| [S-Agent 2.0](./paper-s-agent-2.md) | 推理时调用感知工具 + 场景记忆 | 同一团队的另一条路线：S-Agent 2.0 不训练模型，靠工具读数推理；Holi-World 把世界记录蒸馏成训练数据，训练专用 VL 模型 |

ScanNet AP50 只衡量静态检测；若关心动态物体与时序推理，应看自建 Bench 的分项结果。在[感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)中，它对应「2D→3D 提升与语义建图」层，并向下游提供带时间维度的语义地图。

## 关联页面

- [Auto-labeling Pipelines (自动化标注流水线)](../methods/auto-labeling-pipelines.md) — 静态对象、动态轨迹与问答监督来自不同加工环节，应分别核对标注与独立评测。
- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md) — 时空记录可作为导航记忆的背景，问答成绩不能直接当作闭环导航成功率。

- [Ropedia W0](./paper-ropedia-w0.md) — 跨本体第一视角世界模型。
- [DONIC](./paper-donic.md) — 从人类示范学习双手跟踪控制。
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 感知栈选型闭环知识链枢纽

## 参考来源

- [固定版本原文核对](../../sources/papers/health-next200-102-holi-world.md)

- [论文归档](../../sources/papers/holi-world.md)
- [项目页归档](../../sources/sites/holi-world.md)
- [官方仓库归档](../../sources/repos/holi-world.md)
- [arXiv PDF](https://arxiv.org/pdf/2610.26549)：已通读方法部分（实验与附录以略读为准）：§3.1–3.3、§4 开头

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2610.26549)
- [官方仓库](https://github.com/Ropedia/holi-world)

## 原文核对：评测口径

表 2 中动态追踪 HOTA 在 ADT 为 54.31%、在 HoliWorld-Bench 为 43.14%，采用 0.1 m 轨迹容差；不能直接比较未统一容差的数值。

动态追踪分数只涵盖测试集和阈值，不代替机器人动作任务的闭环评测。
