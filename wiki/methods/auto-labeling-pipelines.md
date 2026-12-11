---
type: method
tags: [data-engine, vlm, labeling, data-collection, machine-learning]
status: complete
updated: 2026-12-11
related:
  - ../concepts/embodied-scaling-laws.md
  - ../methods/vla.md
  - ../queries/demo-data-collection-guide.md
  - ../entities/perceptron-egocentric.md
  - ../entities/paper-hand-visibility-detector.md
  - ./macrodata-egocentric-hand-action.md
sources:
  - ../../sources/papers/perception.md
  - ../../sources/blogs/perceptron_egocentric_api.md
  - ../../sources/blogs/macrodata_egocentric_video_3d_hand_actions.md
  - ../../sources/papers/hand_visibility_detector_arxiv_2608_11574.md
summary: "自动化标注流水线（Auto-labeling Pipelines）利用大视觉语言模型（VLM）自动为海量机器人原始轨迹生成文本描述和成功率标签，极大地降低了具身基础模型的数据准备成本。"
original:
  - ../../sources/papers/perception.md
---

# Auto-labeling Pipelines (自动化标注流水线)

## 一句话定义

**自动化标注流水线** 是构建具身基础模型（Foundation Models）的关键基础设施。它解决了具身智能中最昂贵的环节：**让数据具备语义（Semantic Grounding）**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |
| IMU | Inertial Measurement Unit | 惯性测量单元，提供加速度与角速度 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| API | Application Programming Interface | 应用程序编程接口 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| AI | Artificial Intelligence | 人工智能 |

## 为什么重要

随着遥操作与第一视角视频规模从千小时迈向百万小时，纯人工回放打标在成本与吞吐上均不可持续；自动标注是让清洗与语义对齐可缩放的关键。

## 核心原理与主要任务

## 核心任务

在海量的机器人交互数据（来自遥操作、自主探索或仿真）中，流水线需要自动完成以下标注：

1. **指令生成**：根据视频序列，反向推导出该动作对应的语言指令（如“把红色的球放进篮子里”）。
2. **成功率判定**：自动识别轨迹是否完成了既定目标，作为强化学习的稀疏奖励。
3. **关键帧提取**：识别轨迹中的接触点、转折点，用于训练 [Action Chunking](./action-chunking.md)。

## 主要技术路线

```mermaid
flowchart LR
  V["海量遥操作 / 探索视频与传感器流"] --> P["几何/状态预处理<br/>(关键帧 / 夹爪开合 / 3D 重建)"]
  P --> T["VLM Teacher + Prompt<br/>生成结构化任务指令与成败判定"]
  T --> A["物理对齐校验与人工抽检"]
  A --> D["语义增强具身数据集<br/>(供 VLA / IL / RL 训练)"]
```

现代流水线通常采用 **Teacher-Student 架构**：

- **VLM Teacher**：使用顶尖的多模态大模型（如 GPT-4V, Gemini 1.5 Pro），输入轨迹视频。
- **Prompt Engineering**：设计精细的提示词，要求模型输出标准化的 JSON 描述。
- **后处理**：将 VLM 输出的文本描述与物理传感器数据（关节力矩、IMU）进行对齐校验。

## 代表性项目

- **Auto-RT (DeepMind)**：利用 VLM 在真实的办公环境中自主选择任务、自主执行并自动生成训练数据。
- **CLAW (宇树 G1 数据管线)**：通过物理仿真和组合原子动作，自动生成带精准语言标签的全身运动轨迹。见 [CLAW](./claw.md)。
- **ROSS (Robot Open-world Success Supervision)**：利用视觉语言模型作为通用的奖励函数。
- **SceneVerse++ (BIGAI 等)**：从互联网无标注视频做 SfM 与稠密重建，再自动生成实例分割、[3D 空间 VQA](../concepts/3d-spatial-vqa.md) 与 [VLN](../tasks/vision-language-navigation.md) 监督；侧重 **3D 场景理解** 数据引擎而非单条轨迹描述。见 [SceneVerse++](../entities/sceneverse-pp.md)。
- **Perceptron Egocentric (Perceptron)**：基于 **Mk1** 具身感知模型的托管 API，将机器人/egocentric 视频转为 **原子操作分段 + 子任务标签 + 双手 21 关键点 grounding**；在 **WGO-Bench** 上报告超越 **Gemini Robotics ER-1.6 + Gemini 3.5 Flash** 的 Macrodata 管线，且 with-instruction 成本约为人工标注的 **1/10–1/15**。见 [Perceptron Egocentric](../entities/perceptron-egocentric.md)。
- **Macrodata Egocentric Hand-Action（Macrodata Labs）**：与 WGO **语义分段** 正交的 **几何动作** 轴——RGB-only 开源配方（WiLoR + HaWoR + VGGT-Omega）把 egocentric 视频重建为世界系 **21 关节度量轨迹**；HOT3D **Action MPJPE 52.04 mm**、15.53 FPS@H100。公司专有检测/编排 **未开源**。见 [Macrodata Egocentric Hand-Action](./macrodata-egocentric-hand-action.md)。
- **Hand Visibility Detector（庆应 / AIST 等）**：几何标注的另一刀——冻结 HPE 骨干估计 **逐关节可见性**，给多视 2D 点做加权三角化，HO3D 重投影均值最多降 **10.1%**。这是观测质量门控，不是 VLM 语义标。见 [Hand Visibility Detector](../entities/paper-hand-visibility-detector.md)。
- **TeleOCR（TeleAI，arXiv:2608.12898）**：**文档 VLM** 侧上游——把设备手册、SOP、论文 PDF（含手机拍摄页）解析为结构化文本/表格/公式，供知识库 ingest 或任务库编译；**非** egocentric 轨迹语义标。见 [TeleOCR](../entities/paper-teleocr.md)。

## 带来的优势

- **极低的标注成本**：相比于昂贵的人工标注，API 调用的成本几乎可以忽略不计。
- **数据多样性**：模型可以自动描述轨迹中的环境细节（如“在昏暗的光线下推开木门”），丰富了预训练分布。

## 工程实践

- **抽样人工复核**：对 VLM 自动生成的任务描述与成败标签定期抽检（如每批 50–100 条），量化假阳性率后再决定是否直接入库。
- **结合任务结构信号**：将末端夹爪开合、接触力突变或阶段转换事件与 VLM 帧级打标结合，提高长程任务分段边界精度。

## 局限

- **VLM 幻觉与细粒度盲区**：对遮挡下的微米级装配成败或力控滑移，纯视觉 VLM 仍易误判，关键节点需保留人工质检。

## 关联页面
- [Anneal](../entities/dexgem-anneal.md)：从同一第一视角窗口联合标注双手、米制相机轨迹与子任务文本，分别审计几何和语义输出。
- [具身规模法则 (Scaling Laws)](../concepts/embodied-scaling-laws.md)
- [VLA (Vision-Language-Action Models)](./vla.md)
- [SceneVerse++（互联网 3D 场景数据）](../entities/sceneverse-pp.md)
- [Perceptron Egocentric（子任务分段 + 双手 grounding API）](../entities/perceptron-egocentric.md)
- [Macrodata Egocentric Hand-Action（度量 3D 手轨迹）](./macrodata-egocentric-hand-action.md)
- [Hand Visibility Detector（逐关节可见性）](../entities/paper-hand-visibility-detector.md)
- [TeleOCR（文档 PDF 结构化）](../entities/paper-teleocr.md)
- [演示数据采集指南](../queries/demo-data-collection-guide.md)

## 参考来源
- Ahn, M., et al. (2024). *Auto-RT: Embodied AI with Foundation Models*.
- [Google DeepMind Blog on Scaling Robot Learning](https://deepmind.google/discover/blog/scaling-robot-learning-with-auto-rt/).
- [SceneVerse++ 原始资料](../../sources/repos/sceneverse-pp.md) — 网页视频重建与 3D 自动标注流水线案例（CVPR 2026）
- [perceptron_egocentric_api.md](../../sources/blogs/perceptron_egocentric_api.md) — WGO-Bench 子任务自动标注 SOTA 与成本对照（2026-07）
- [macrodata_egocentric_video_3d_hand_actions.md](../../sources/blogs/macrodata_egocentric_video_3d_hand_actions.md) — egocentric → 度量手轨迹开源配方与 Action MPJPE（2026-08）
- [hand_visibility_detector_arxiv_2608_11574.md](../../sources/papers/hand_visibility_detector_arxiv_2608_11574.md) — 可见性加权多视三角化（几何标注门控）

## 推荐继续阅读

- [Embodied Data Cleaning](../concepts/embodied-data-cleaning.md)
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)
