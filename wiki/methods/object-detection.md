---
type: method
tags:
  - computer-vision
  - object-detection
  - perception
  - real-time
  - robotics
status: complete
updated: 2027-01-02
related:
  - ../entities/bottle-line-counter.md
  - ../entities/libreyolo26.md
  - ../entities/ultralytics-mcp.md
  - ../entities/paper-archeone-3d.md
  - ../entities/paper-loopdvr.md
  - ../entities/transformer-cv-curriculum.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ../concepts/vision-backbones.md
  - ../comparisons/cnn-vs-vit-backbones.md
  - ../concepts/visual-representation-for-policy.md
  - ../queries/perception-backbone-selection.md
  - ../entities/paper-yolo-unified-realtime-detection.md
  - ../entities/ultralytics.md
  - ../entities/tennis-vision.md
  - ../entities/roboflow-trackers.md
  - ../entities/paper-resnet-deep-residual-learning.md
  - ../entities/rf-detr.md
  - ../entities/paper-annotator-free-object-detection-foundation-model-collaboration.md
  - ../tasks/manipulation.md
  - ../tasks/humanoid-soccer.md
  - ../overview/autonomous-driving-core-algorithms-series.md
original:
  - ../../sources/papers/yolo_v1_perception_stack_reading_1506_02640_reading_psl.md
  - ../../sources/papers/faster_rcnn_reading_arxiv_1506_01497_reading_od3.md
sources:
  - ../../sources/papers/yolo_arxiv_1506_02640.md
  - ../../sources/papers/resnet_arxiv_1512_03385.md
  - ../../sources/papers/vision_backbone_detection_classics.md
  - ../../sources/papers/rf_detr_arxiv_2511_09554.md
  - ../../sources/papers/annotator_free_object_detection_arxiv_2611_06195.md
  - ../../sources/repos/ultralytics.md
  - ../../sources/repos/roboflow-trackers.md
  - ../../sources/blogs/wechat_shenlan_ai_ad_2d_detection.md
  - ../../sources/blogs/wechat_shenlan_ai_ad_3d_detection.md
summary: "目标检测在图像中定位并分类物体；两阶段 R-CNN 族精度高，YOLO 等单阶段方法以端到端回归实现机载实时感知，DETR/RF-DETR 等无 NMS Transformer 路线在 ViT 骨干下补齐精度–延迟前沿；车载侧另有单目/双目/LiDAR 3D 检测选型轴，是机器人导航与操作视觉栈的核心模块。"
---

# 目标检测（Object Detection）

## 一句话定义

**目标检测**在给定图像中同时回答 **「有什么物体」** 与 **「在哪里（边界框）」**；在机器人中它为 **抓取、导航、人机交互** 提供 **物体级语义与几何锚点**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| mAP | mean Average Precision | 检测精度标准指标 |
| R-CNN | Regions with CNN features | 区域 CNN 两阶段检测开山工作 |
| RPN | Region Proposal Network | Faster R-CNN 中的可学习提议子网 |
| YOLO | You Only Look Once | 单次回归实时检测范式 |
| DETR | DEtection TRansformer | 集合预测、无 anchor/NMS 的检测 Transformer |
| IOU | Intersection over Union | 框重叠率，训练与评估核心量 |
| NMS | Non-Maximum Suppression | 去重后处理 |
| FPN | Feature Pyramid Network | 多尺度特征金字塔 |

## 为什么重要

- **操作前置：** 抓取管线常依赖 **6DoF 位姿估计** 或 **候选框**（见 [Manipulation](../tasks/manipulation.md)）；检测质量直接决定后续规划可否启动。
- **实时闭环：** 移动机器人、足球人形（[Humanoid Soccer](../tasks/humanoid-soccer.md)）需要 **>10–30 FPS** 感知；[YOLO v1](../entities/paper-yolo-unified-realtime-detection.md) 确立了 **单次回归** 的可行路线。
- **与分类/分割分工：** 检测输出 **稀疏实例框**；语义分割给 **逐像素类**；实例分割二者兼有——机器人任务按 **延迟与输出形式** 选型。

## 主要技术路线

### 两阶段：区域提议 + 分类

| 阶段 | 代表 | 特点 |
|------|------|------|
| R-CNN | Girshick et al. | Selective Search 提议 → CNN 特征 → SVM；慢 |
| Fast R-CNN | 共享卷积特征 | 比 R-CNN 快，仍依赖外部提议 |
| Faster R-CNN | RPN + RoI | 端到端训练，**ResNet-FPN** 骨干常见；精度高、延迟较大 |

**机器人语境：** 离线标注、高精度抓取、算力充足的服务器侧感知。

### 单阶段：密集预测 / 回归

| 方法 | 核心思想 | 典型性能（论文时代） |
|------|----------|----------------------|
| [YOLO v1](../entities/paper-yolo-unified-realtime-detection.md) | S×S 网格一次回归 | 63.4 mAP @ **45 FPS** |
| [YOLO26](../entities/paper-yolo26-unified-realtime-e2e-vision.md) | DFL-free NMS-free 双头 + MuSGD/STAL | 40.9–57.5 mAP @ **1.7–11.8 ms**（T4 TRT） |
| SSD | 多尺度 default boxes | 精度与速度折中 |
| RetinaNet | Focal loss 平衡难易样本 | 单阶段逼近两阶段精度 |

**机器人语境：** 机载实时 **球体/障碍/人** 检测；后续 YOLOv5–v8/v11/v26、TensorRT 加速为工程主流——统一入口见 [Ultralytics](../entities/ultralytics.md)。

### 端到端 Transformer：DETR / RF-DETR（无 NMS）

| 方法 | 核心思想 | 典型性能（近期） |
|------|----------|------------------|
| DETR | 集合预测 + Hungarian 匹配 | 精度高、早期训练慢 |
| RT-DETR / LW-DETR | 实时化 hybrid encoder + 轻量 decoder | 接近 YOLO 延迟 |
| [RF-DETR](../entities/rf-detr.md) | **DINOv2 骨干 + weight-sharing NAS**；一次训练后在 Pareto 前沿选分辨率/decoder 深度 | **RF-DETR-L 56.5 AP @ 6.8 ms**；2XL **首破 60 AP**（COCO, T4 TRT FP16） |

**机器人语境：** 需要 **无 NMS 确定性延迟**、**ViT 域迁移**（如 RF100-VL 类垂直数据集）或 **检测+分割统一 API** 时，[RF-DETR](../entities/rf-detr.md) 是 YOLO 之外的工程选项；开放词汇/语言指令仍走 GroundingDINO 等 VLM 路线。

### 车载扩展：2D 四大族与 3D 传感器路线

深蓝AI 专辑将车载 **2D** 划为两阶段 Anchor、单阶段 CNN Anchor（含 YOLO v3–v9）、Anchor-Free、Transformer（含 DETR）四族；**3D** 则按 **单目 / 双目 / LiDAR（含多模态）** 选型——PointPillars 偏量产实时，CenterPoint 衔接 MOT。完整表见 [《自动驾驶核心算法盘点》专栏技术地图](../overview/autonomous-driving-core-algorithms-series.md)；勿把 COCO mAP 直接当成 KITTI/nuScenes 3D 结论。

### 流程总览

```mermaid
flowchart TB
  subgraph two_stage [两阶段 Faster R-CNN]
    img1[图像] --> backbone1[骨干 CNN\n如 ResNet-FPN]
    backbone1 --> rpn[RPN 提议框]
    rpn --> roi[RoI 对齐 + 分类回归]
    roi --> out1[检测框]
  end
  subgraph one_stage [单阶段 YOLO]
    img2[图像] --> backbone2[单次 CNN]
    backbone2 --> grid[S×S 网格回归]
    grid --> out2[检测框]
  end
```

### 在感知链中的位置：骨干特征 → 检测头 → 策略输入

检测头并非终点，而是「**骨干特征 → 检测/分割头 → 策略输入**」衔接链的中间环节：上游由 [视觉骨干](../concepts/vision-backbones.md) 提供多尺度特征（骨干族取舍见 [CNN vs ViT 对比](../comparisons/cnn-vs-vit-backbones.md)），检测头将其转成 **结构化的物体框/掩码/ROI**，再作为策略的显式输入——这是与「骨干特征图直喂策略」并列的两条接法之一（见 [视觉表征作为策略输入](../concepts/visual-representation-for-policy.md)）。要结构化物体就接检测头、要整图语义就走表征直喂，三类选型决策树见 [感知骨干/表征选型 Query](../queries/perception-backbone-selection.md)。

## 误差画像与组合

YOLO v1 误差分析（相对 Fast R-CNN）：
- **定位错误** 占比最高——小目标、密集场景尤甚。
- **背景误报** 显著更少——全图上下文的优势。
- **组合策略：** YOLO 对 Fast R-CNN 重打分可 **+3.2 mAP**，利用互补误差结构。

## 方法栈

按「提议方式 → 预测头 → 后处理」三层归纳上文路线：两阶段（RPN 提议 + RoI 分类回归，NMS 后处理）、单阶段（网格/密集回归，NMS 或无 NMS 双头）、集合预测 Transformer（Hungarian 匹配，无 NMS）。Faster R-CNN 原文（arXiv:1506.01497）的核心是 RPN 与检测网共享卷积特征，使提议开销约 10 ms；详细对比见上文「主要技术路线」。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as YOLO CLI
  participant M as Model.predict
  participant P as DetectionPredictor
  participant B as AutoBackend
  U->>M: 解析 model、source 与 task 并调用 predict
  M->>P: 初始化或更新预测器，CLI 进入 predict_cli
  P->>P: setup_source 加载图像流并 preprocess
  P->>B: inference 送入图像张量
  B->>P: 返回检测头原始输出
  P->>P: postprocess 执行 NMS 并恢复原图坐标
  P->>M: 流式产生 Results
```

以 Ultralytics 的 detect predict 任务为例，缩放后的框会映射回各自原图坐标。

> 核对依据（2026-12-07，静态阅读）：[`ultralytics/ultralytics@5e726e9c`](https://github.com/ultralytics/ultralytics/tree/5e726e9c57209907d7a0d2dd91307c1863a18268) 的 [`ultralytics/cfg/__init__.py`](https://github.com/ultralytics/ultralytics/blob/5e726e9c57209907d7a0d2dd91307c1863a18268/ultralytics/cfg/__init__.py)、[`ultralytics/engine/model.py`](https://github.com/ultralytics/ultralytics/blob/5e726e9c57209907d7a0d2dd91307c1863a18268/ultralytics/engine/model.py)、[`ultralytics/engine/predictor.py`](https://github.com/ultralytics/ultralytics/blob/5e726e9c57209907d7a0d2dd91307c1863a18268/ultralytics/engine/predictor.py)、[`ultralytics/models/yolo/detect/predict.py`](https://github.com/ultralytics/ultralytics/blob/5e726e9c57209907d7a0d2dd91307c1863a18268/ultralytics/models/yolo/detect/predict.py)。

## 工程实践

- **提议数与 NMS 阈值是可调旋钮：** Faster R-CNN 原文（arXiv:1506.01497）在 RPN 后以 IoU 0.7 做 NMS，约留 2000 个提议、测试取 top-300；消融显示 NMS 不损精度、去掉分类分数后 100 提议时 mAP 大幅下降，说明排序质量比数量更关键。
- **延迟口径要写清：** 原文在 K40 上 VGG-16 全流程约 198 ms（5 fps）、ZF 约 59 ms（17 fps）；YOLO v1 为 45 FPS。不同年代 GPU 与 TensorRT 部署不可直接比较，机载选型以目标硬件实测为准（推断）。
- **Anchor 设计与数据匹配：** 原文默认 3 尺度 × 3 长宽比；单一 anchor 降 3–4 mAP。小目标（球、远处行人）场景应核对最小 anchor/步长是否覆盖目标尺寸（推断，原文步长为 16 像素）。
- **预训练数据规模显著：** 原文中加入 COCO 预训练使 VOC 2007 mAP 从 73.2 升至 78.8；机器人垂直场景微调前优先用大数据集初始化。
- **部署入口：** 一阶段/端到端路线统一用 [Ultralytics](../entities/ultralytics.md) 或 [RF-DETR](../entities/rf-detr.md)；模型选型流程见 [目标检测模型选型 Query](../queries/object-detection-model-selection.md)。

## 常见误区或局限

- **误区：「mAP 高就等于机器人能用。」** 实机还需考虑 **相机标定、延迟、类别开放集、遮挡与运动模糊**。
- **误区：「只换最新 YOLO 就够。」** 数据分布（仿真纹理 vs 真机）、**输入分辨率与 NMS 阈值** 往往比架构版本更敏感。
- **局限：** 纯 2D 框不提供 **完整 6DoF**；操作常需级联 **深度/点云/位姿网络**。

## 伪装目标数据增强：CamoDreamer

[CamoDreamer（ACM MM 2026）](../entities/paper-camodreamer-context-decoupled-camouflage-generation.md) 在输入前景掩码和背景检索库的条件下，用 CCB/CDAS/FACB 生成与环境视觉协调的伪装图像。其作者在 LAKE-RED 训练数据合成后，以 ZoomNet 的 CAMO、COD10K、NC4K 伪装目标识别/分割测试检验增强价值；这是**图像级合成数据实验，不是机器人实时目标框检测或真机结果**。截至 2026-11-11 官方仓库无可运行代码。

## 免人工目标域标注：基础模型协作 + 自精炼（2026）

[Annotator-Free Object Detection via Foundation Model Collaboration](../entities/paper-annotator-free-object-detection-foundation-model-collaboration.md)（arXiv:2611.06195）将 **SAM 候选 → CLIP 语义对齐 → LVLM 词表/标注 → YOLO World 自精炼** 组合为目标数据集无需人工 bbox/类别标签的离线构建管线；原文报告 COCO **60.8 AP**、LVIS **47.4 AP**（AP@[.50:.95]）。Landmark 聚类用于摊销 LVLM 离线查询，**并非**直接增加机载推理 FPS。COCO OVD 的一个对照实验使用基础类 ground truth 训练，且截至 2026-11-23 未发现本文公开可运行代码，详见论文独立节点的监督/性能口径说明。

## 关联页面

- [Bottle Line Counter](../entities/bottle-line-counter.md) — 固定单目产线的 4,422 B 压缩 CNN 与整数规则检测，越线时刻/确认时刻分别统计；用不同拍摄条件的留出集检验退化，不能把模拟器虚拟时延当机载性能。

- [LibreYOLO26](../entities/libreyolo26.md) — 区分同名独立 YOLO 家族、T4 模型计时与机器人完整链路，以及 Apache 声明和上游训练权重许可边界。

- [Ultralytics MCP](../entities/ultralytics-mcp.md) — 作为检测模型研发工具，连接自动候选标注、独立验证及导出；部署时仍需评测机载推理。
- [ArcheOne-3D](../entities/paper-archeone-3d.md)：比较按类别找目标和按语言指代直接输出米制三维框。

- [LoopDVR](../entities/paper-loopdvr.md)：在检测器内跨层共享权重，适合分别比较参数、显存和延迟。
- [基础模型协作免标注检测（独立论文）](../entities/paper-annotator-free-object-detection-foundation-model-collaboration.md) — 目标域伪标签自动生成和开放世界检测器自精炼
- [CamoDreamer：上下文解耦伪装图像生成](../entities/paper-camodreamer-context-decoupled-camouflage-generation.md) — 伪装目标识别训练数据合成与下游验证

- [视觉骨干（概念）](../concepts/vision-backbones.md)
- [CNN vs ViT 视觉骨干（对比）](../comparisons/cnn-vs-vit-backbones.md)
- [视觉表征作为策略输入（概念）](../concepts/visual-representation-for-policy.md)
- [感知骨干/表征选型 Query](../queries/perception-backbone-selection.md)
- [ResNet（论文实体）](../entities/paper-resnet-deep-residual-learning.md)
- [YOLO v1（论文实体）](../entities/paper-yolo-unified-realtime-detection.md)
- [RF-DETR（实体）](../entities/rf-detr.md)
- [Manipulation（任务）](../tasks/manipulation.md)
- [Humanoid Soccer（任务）](../tasks/humanoid-soccer.md)
- [Booster RoboCup Demo](../entities/booster-robocup-demo.md)
- [Visual Servoing（方法）](./visual-servoing.md)
- [Query：目标检测模型选型](../queries/object-detection-model-selection.md)
- [Ultralytics YOLO](../entities/ultralytics.md)
- [Tennis-Vision](../entities/tennis-vision.md) — 广播网球：出点率 ≠ 定位精度；更大 YOLO 检人已饱和
- [Roboflow Trackers](../entities/roboflow-trackers.md) — 复用检测框并比较多目标跟踪算法
- [《自动驾驶核心算法盘点》专栏技术地图](../overview/autonomous-driving-core-algorithms-series.md) — 车载 2D/3D 检测与跟踪上游

## 参考来源
- [基础模型协作免标注目标检测论文核对](../../sources/papers/annotator_free_object_detection_arxiv_2611_06195.md)

- [YOLO v1 论文摘录（arXiv:1506.02640）](../../sources/papers/yolo_arxiv_1506_02640.md)
- [ResNet 论文摘录（arXiv:1512.03385）](../../sources/papers/resnet_arxiv_1512_03385.md)
- [经典视觉骨干与检测文献簇](../../sources/papers/vision_backbone_detection_classics.md)
- [RF-DETR 论文摘录（arXiv:2511.09554）](../../sources/papers/rf_detr_arxiv_2511_09554.md)
- [Ultralytics 仓库归档](../../sources/repos/ultralytics.md)
- [Roboflow Trackers 仓库归档](../../sources/repos/roboflow-trackers.md)
- [深蓝AI 2D 目标检测篇](../../sources/blogs/wechat_shenlan_ai_ad_2d_detection.md)
- [深蓝AI 3D 目标检测篇](../../sources/blogs/wechat_shenlan_ai_ad_3d_detection.md)

## 推荐继续阅读

- [YOLO 论文 PDF](https://arxiv.org/pdf/1506.02640.pdf)
- [Faster R-CNN](https://arxiv.org/abs/1506.01497)
- [Ultralytics](../entities/ultralytics.md) — YOLO 工程主仓
- [RF-DETR 文档](https://rfdetr.roboflow.com/latest/)（实时 DETR 微调与部署）
