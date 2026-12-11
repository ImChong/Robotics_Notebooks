---

type: entity
tags:
  - paper
  - computer-vision
  - object-detection
  - real-time
  - perception
  - robotics
  - ai2
  - uw
status: complete
updated: 2026-12-11
arxiv: "1506.02640"
venue: "CVPR 2016"
code: https://github.com/pjreddie/darknet
related:
  - ./transformer-cv-curriculum.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ../methods/object-detection.md
  - ../concepts/vision-backbones.md
  - ./paper-resnet-deep-residual-learning.md
  - ./ultralytics.md
  - ./paper-yolo26-unified-realtime-e2e-vision.md
  - ./booster-robocup-demo.md
  - ../tasks/humanoid-soccer.md
sources:
  - ../../sources/papers/yolo_arxiv_1506_02640.md
  - ../../sources/papers/vision_backbone_detection_classics.md
  - ../../sources/repos/ultralytics.md
original:
  - ../../sources/papers/yolo_arxiv_1506_02640.md
summary: "YOLO v1（arXiv:1506.02640）将目标检测重构为单次 CNN 回归，在 Pascal VOC 上达 63.4 mAP @ 45 FPS，开启端到端实时检测范式并深刻影响机器人机载感知栈。"
---

# YOLO v1（You Only Look Once）

**YOLO**（You Only Look Once）是 Joseph Redmon 等提出的 **统一实时目标检测** 方法（arXiv:1506.02640，CVPR 2016）。它将检测从「区域提议 + 分类器」的多阶段管线 **压缩为单次前向回归**：整图经单一卷积网络直接输出网格单元上的 **边界框坐标 + 置信度 + 类别概率**，在 Titan X 上实现 **45 FPS**，是后续 **YOLO 系列** 与大量机器人实时感知系统的起点。

## 一句话定义

**把检测当成从像素到框坐标的端到端回归，一次看完整张图就输出所有目标，用速度换部分定位精度，但显著减少背景误报。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| YOLO | You Only Look Once | 单次前向回归的实时目标检测范式 |
| mAP | mean Average Precision | 检测任务标准精度指标 |
| IOU | Intersection over Union | 预测框与真值框重叠率 |
| NMS | Non-Maximum Suppression | 抑制重叠冗余检测框的后处理 |
| FPS | Frames Per Second | 每秒处理帧数，实时性指标 |
| VOC | Pascal Visual Object Classes | 经典目标检测基准数据集 |
| CNN | Convolutional Neural Network | 卷积神经网络，处理图像/深度感知 |

## 为什么重要

- **范式转换：** 首次在 **精度可接受** 的前提下把检测做到 **真·实时**（>30 FPS），证明 **单网络端到端优化** 可行。
- **全局上下文：** 与滑动窗口 / R-CNN 局部 patch 不同，YOLO 训练与推理时 **看到全图**，背景假阳性约为 Fast R-CNN 的 **三分之一**。
- **机器人落地广泛：** 从 RoboCup [Booster 演示](./booster-robocup-demo.md) 的 YOLOv8，到人形足球 [寻球模块](../tasks/humanoid-soccer.md)，**YOLO 谱系** 仍是机载边缘设备的主流选择之一；工程入口见 [Ultralytics](./ultralytics.md)。

## 核心结构

| 模块 | 作用 |
|------|------|
| **S×S 网格** | VOC 设定 **S=7**；物体中心落入的格子负责检测该物体 |
| **每格预测** | **B=2** 个框（5 维：x,y,w,h,conf）+ **C=20** 条件类概率 → **7×7×30** 张量 |
| **骨干网络** | 24 conv + 2 FC，受 GoogLeNet 启发；ImageNet 预训练后 **448×448** 微调 |
| **损失设计** | $\lambda_{\text{coord}}=5$ 加重框回归；$\lambda_{\text{noobj}}=0.5$ 抑制空格子置信度；**responsible predictor** 按 IOU 分配责任 |
| **Fast YOLO** | 9 层卷积轻量版：**155 FPS**，mAP 52.7% |

### 检测流水线

```mermaid
flowchart LR
  img[输入图像] --> resize["Resize 448×448"]
  resize --> cnn["24-layer CNN\n(ImageNet 预训练)"]
  cnn --> tensor["7×7×30 预测张量"]
  tensor --> thresh[置信度阈值]
  thresh --> nms[可选 NMS]
  nms --> det[最终检测框]
```

## 方法栈

- **输入与输出编码（§2）：** 整图缩放至 $448\times 448$，划分为 $S\times S$ 网格（VOC 取 $S=7$）；每格预测 $B=2$ 个边界框 $(x,y,w,h,\text{conf})$（其中 $(x,y)$ 为相对所在格子边界的偏移、$(w,h)$ 为相对整图归一化宽高）与 $C=20$ 个条件类别概率 $\Pr(\text{Class}_i\mid\text{Object})$，输出 $7\times 7\times 30$ 张量。推理时将条件类概率与框置信度 $\Pr(\text{Object})\cdot\text{IOU}_{\text{pred}}^{\text{truth}}$ 相乘得到每框的类别特定置信度，并经阈值过滤与可选 NMS（在 VOC 上提升约 **2–3% mAP**）。
- **多部件平方和损失（§2.2 式 3）：** 对有物体格子的坐标误差加权 $\lambda_{\text{coord}}=5$、宽高预测取平方根 $\sqrt{w},\sqrt{h}$ 以部分缓解大小框误差等权；仅对当前与真值 **IOU 最高** 的「responsible predictor」计算坐标与正样本置信度损失；对不含物体的格子用 $\lambda_{\text{noobj}}=0.5$ 压低背景置信度梯度；仅在物体出现的格子上惩罚分类平方误差。

## 实验与评测

- **PASCAL VOC 2007 实时对比（§4.1 Table 1，Titan X）：** **YOLO 63.4 mAP @ 45 FPS**（无 batching 延迟 <25 ms）；**Fast YOLO 52.7 mAP @ 155 FPS**；**YOLO VGG-16 66.4 mAP @ 21 FPS**。对照：Faster R-CNN VGG-16 **73.2 mAP @ 7 FPS**、Faster R-CNN ZF **62.1 mAP @ 18 FPS**、Fast R-CNN **70.0 mAP @ 0.5 FPS**、30Hz DPM **26.1 mAP**。
- **VOC 2007 误差分析（§4.2 Figure 4）：** 在每类 top-$N$ 检测中，YOLO 的定位误差占 **19.0%**（Fast R-CNN 为 **8.6%**），而背景假阳性仅 **4.75%**（Fast R-CNN 为 **13.6%**，约为 YOLO 的 **3 倍**）；YOLO Correct 为 **65.5%**（Fast R-CNN 为 **71.6%**）。
- **与 Fast R-CNN 互补组合（§4.3–§4.4）：** 用 YOLO 重打分过滤背景误报，在 VOC 2007 上将最佳 Fast R-CNN 从 71.8 提升至 **75.0 mAP（+3.2）**（而不同 Fast R-CNN 集成仅 +0.3–0.6）；在 VOC 2012 leaderboard 上，YOLO 单模型 **57.9 mAP**，**Fast R-CNN + YOLO** 组合达 **70.7 mAP**（相对 Fast R-CNN 68.4 **+2.3**）。
- **跨域泛化（§4.5 Figure 5）：** 在自然图像训练后迁移至艺术画人物检测，**Picasso** 上 YOLO 达 **53.3 AP / 0.590 F1**（R-CNN 10.4 / 0.226，DPM 37.8 / 0.458）；**People-Art** 上 YOLO 达 **45 AP**（R-CNN 26，DPM 32），退化显著小于依赖 Selective Search 的 R-CNN。

## 源码运行时序图

入口：训练 `./darknet yolo train cfg/yolov1.cfg [权重]`；单图推理 `./darknet yolo test cfg/yolov1.cfg yolov1.weights data/dog.jpg`；摄像头 `./darknet yolo demo cfg/yolov1.cfg yolov1.weights`。

```mermaid
sequenceDiagram
  autonumber
  participant Main as examples/darknet.c main
  participant Y as examples/yolo.c run_yolo
  participant P as src/parser.c parse_network_cfg
  participant D as src/data.c load_data_region
  participant N as src/network.c train_network 与 network_predict
  participant L as src/detection_layer.c
  participant B as src/box.c do_nms_sort

  Main->>Y: argv[1] 为 yolo 时调用 run_yolo
  Y->>P: train_yolo 或 test_yolo 内 load_network 读取 yolov1.cfg 与权重
  P-->>Y: 构建 conv local connected 与 detection 层
  opt train 子命令
    loop 直到 max_batches
      Y->>D: load_data_in_thread REGION_DATA 读取 train.txt 图像与 labels
      D-->>Y: 缩放抖动后的图像与 S x S 网格真值
      Y->>N: train_network 前向反向与更新
      N->>L: forward_detection_layer 按 IOU 选责任框并计算损失
      Y->>Y: 定期 save_weights 到 backup 目录
    end
  end
  opt test 子命令
    Y->>N: load_image_color 与 resize_image 后 network_predict
    N->>L: forward_detection_layer 输出 7x7x30 张量
    Y->>L: get_network_boxes 经 get_detection_detections 解码框与类别分数
    Y->>B: do_nms_sort 阈值 0.4
    Y->>Y: draw_detections 并 save_image 写出 predictions
  end
```

图依据：`pjreddie/darknet@f6afaab`（2026-12-07 核对），通读了 `examples/darknet.c`、`examples/yolo.c`、`src/detection_layer.c`、`cfg/yolov1.cfg` 及 `src/data.c` / `src/parser.c` / `src/network.c` 中相关入口。`train_yolo` 内训练列表 `/data/voc/train.txt` 与备份目录 `/home/pjreddie/backup/` 为硬编码路径，复现需先改源码并用 `scripts/voc_label.py` 生成标签；未下载权重、未编译运行；仓库 README 当前已改写为 YOLOv7 指引，v1 路径仅依据代码与 cfg。

## 工程实践

- **开源与代码入口：** 论文官方训练与推理框架为 C/CUDA 编写的 **Darknet**（[pjreddie/darknet](https://github.com/pjreddie/darknet)，已开源）；仓库当前 README 主页已更新为 YOLOv7 指引，但 v1 源码与配置仍保留在 `cfg/yolov1.cfg`、`cfg/yolov1-tiny.cfg`、`examples/yolo.c` 与 `src/detection_layer.c`。
- **两阶段训练配方（原文 §2.2）：**
  1. **ImageNet 预训练：** 取前 20 层卷积接平均池化与全连接层，在 ImageNet 1000 类（$224\times 224$）上训练约 1 周，ImageNet 2012 验证集 single-crop top-5 准确率达 **88%**。
  2. **升分辨率检测微调：** 在预训练卷积后追加 4 层随机初始化卷积与 2 层全连接，输入升至 **$448\times 448$**；在 PASCAL VOC 2007+2012 上训练约 **135 epochs**（`batch=64`，`momentum=0.9`，`decay=0.0005`）。
  3. **学习率预热与退火：** 初始几个 epoch 从 $10^{-3}$ 缓升至 $10^{-2}$（避免初期梯度不稳定发散），之后 $10^{-2}$ 训 **75 epochs**、$10^{-3}$ 训 **30 epochs**、$10^{-4}$ 训 **30 epochs**。
  4. **正则与增强：** 除末层使用线性激活外其余均用 Leaky ReLU（负斜率 `0.1`）；首层 FC 后接 `dropout=0.5`；随机缩放与平移抖动幅度达 **20%**，并在 HSV 空间随机调整曝光与饱和度至多 **1.5 倍**。
- **论文描述 vs 仓内 `cfg/yolov1.cfg` 实测差异：** 论文 §2.1 为 24 conv + 2 FC（输出 $7\times 7\times 30=1470$，无 BN）；Darknet 仓库现存 `cfg/yolov1.cfg`（`f6afaab`）启用了 `batch_normalize=1`、用 1 层 `[local]`（256 filters）接 1 层 `[connected]`（`output=1715`），并在 `[detection]` 段设 `side=7`、`num=3`（即每格 3 个框，$7\times 7\times(3\times 5+20)=1715$）、`sqrt=1`、`rescore=1`、`coord_scale=5`、`noobject_scale=.5`、`jitter=.2`。
- **推理后处理与复现注意：** `examples/yolo.c` 中 `run_yolo` 默认置信度阈值 `thresh=0.2`，`test_yolo` 使用 `do_nms_sort(..., nms=0.4)`；原文 §2.3 实测每图输出 **98 个框**，NMS 带来 **2–3% mAP** 收益。`train_yolo` 硬编码了 `/data/voc/train.txt` 与 `/home/pjreddie/backup/`，复现前需修改路径并运行 `scripts/voc_label.py` 准备数据；现代机器人机载检测部署建议直接选用 [Ultralytics](./ultralytics.md) 的工程化版本（YOLOv8 / YOLO11 / [YOLO26](./paper-yolo26-unified-realtime-e2e-vision.md)）。

## 结论

**YOLO v1 的贡献不是刷高精度，而是证明「单网络端到端回归」能把检测推到真·实时且精度仍可接受——它明码标价地用定位精度换延迟，并顺带拿到了全图上下文。**

- 真正的差异化优势是 **看全图**：背景假阳性（**4.75%**）约为 Fast R-CNN（**13.6%**）的 **三分之一**，因此两者互补而非替代——VOC 2007 组合可 **+3.2 mAP**（71.8 → 75.0），VOC 2012 上达 **70.7 mAP**（+2.3）。
- 速度–精度取舍摆在明处：**63.4 mAP @ 45 FPS**，Fast YOLO **52.7 mAP @ 155 FPS**；对比 Faster R-CNN VGG-16 的 73.2 mAP @ 7 FPS，是「真·实时 vs 准实时」的分界。
- 主要失败模式来自 **v1 的网格设计**：每格仅 2 框 + 1 类、物体须落在格中心附近，对小目标（VOC 2012 上 bottle/sheep/tv 等比 R-CNN 低 8–10 点）与密集目标吃力；sum-squared error 对大小框的误差权重也不优。
- 泛化是个被低估的附带结论：在 **artwork**（Picasso AP 53.3 / People-Art AP 45）跨域上优于 DPM / R-CNN，与「学到的是全局表征而非局部 patch」一致。
- 今天的落地价值在 **谱系而非 v1 本身**：机载边缘部署走 [Ultralytics](./ultralytics.md) 的当代版本，选型判据是延迟预算与目标尺度，而不是「单阶段一定不如两阶段」。

## 与其他工作对比

- 相对 **Fast R-CNN**：YOLO **定位错误更多**（19.0% vs 8.6%），但 **背景误报约少 3×**（4.75% vs 13.6%）；VOC 2007 组合可 **+3.2 mAP**（75.0）。
- 相对 **Faster R-CNN**：基础版 YOLO 精度低于 Faster R-CNN VGG-16（63.4 vs 73.2 mAP），但速度 **45 FPS vs 7 FPS**（约 6×）；YOLO VGG-16 版为 **66.4 mAP @ 21 FPS**，Faster R-CNN ZF 为 **62.1 mAP @ 18 FPS**。
- 相对 **DPM / 滑动窗口**：**单网络端到端**，无需分模块调参；速度与精度均大幅领先 30Hz DPM（26.1 mAP @ 30 FPS）。

## 常见误区或局限

- **误区：「YOLO 精度一直不如两阶段。」** v1 时代确实 **定位错误占主导**，但后续 YOLOv3–v8 已大幅缩小差距；选型应看 **延迟预算** 与 **目标尺度**。
- **局限（v1）：** 每格仅 **2 框 + 1 类**，对 **小目标与密集目标** 吃力；框回归用 sum-squared error，大小框误差权重不优。
- **工程注意：** 网格设计带来 **强空间先验**——物体必须落在某格中心附近才被该格负责；后续版本引入 **anchor / 多尺度** 缓解。

## 关联页面

- [Query：机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 本页属**第②层 2D 检测/分割选型**（单阶段实时检测奠基范式）
- [目标检测（方法）](../methods/object-detection.md)
- [视觉骨干（概念）](../concepts/vision-backbones.md)
- [ResNet（论文实体）](./paper-resnet-deep-residual-learning.md)
- [Ultralytics YOLO（工程仓）](./ultralytics.md)
- [Booster RoboCup Demo](./booster-robocup-demo.md)
- [Humanoid Soccer（任务）](../tasks/humanoid-soccer.md)

## 参考来源

- [YOLO v1 论文摘录（arXiv:1506.02640）](../../sources/papers/yolo_arxiv_1506_02640.md)
- [经典视觉骨干与检测文献簇](../../sources/papers/vision_backbone_detection_classics.md)
- [Ultralytics 仓库归档](../../sources/repos/ultralytics.md)

## 推荐继续阅读

- 论文 PDF：<https://arxiv.org/pdf/1506.02640.pdf>
- 项目页：<http://pjreddie.com/yolo/>
- Darknet：<https://github.com/pjreddie/darknet>
- [Ultralytics](./ultralytics.md) — 当代 YOLO 工程谱系
- [Fast R-CNN](https://arxiv.org/abs/1504.08083)（误差分析对照）
- [Faster R-CNN](https://arxiv.org/abs/1506.01497)（两阶段准实时路线）
