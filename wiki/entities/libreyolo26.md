---
type: entity
project_id: libreyolo26
title: "LibreYOLO26：五任务 Apache-2.0 视觉模型家族"
project: https://www.libreyolo.com/research/libreyolo26
code: https://github.com/LibreYOLO/libreyolo26
weights: https://huggingface.co/LibreYOLO/LibreYOLO26m
doi: "10.5281/zenodo.25725781"
repository_owner: LibreYOLO
tags: [computer-vision, object-detection, instance-segmentation, pose-estimation, real-time, perception]
status: complete
updated: 2027-01-01
summary: "独立于 Ultralytics 的 CNN 模型族，五任务五大小，共25个完成任务权重；检测 n 41.78 AP/1.8ms、xl 57.71 AP/14ms（T4 模型计时），Apache-2.0 声明仍需核实 Objects365 上游权重权利。"
original:
  - ../../sources/sites/libreyolo26-project.md
  - ../../sources/repos/libreyolo26.md
  - ../../sources/models/libreyolo26-hf.md
sources:
  - ../../sources/sites/libreyolo26-project.md
  - ../../sources/repos/libreyolo26.md
  - ../../sources/models/libreyolo26-hf.md
related:
  - ../methods/object-detection.md
  - ../methods/robot-visual-perception.md
  - ./paper-yolo26-unified-realtime-e2e-vision.md
  - ./rf-detr.md
  - ../tasks/humanoid-soccer.md
---

# LibreYOLO26：五任务独立实时视觉模型家族 / Independent real-time vision models

## 一句话定义

用 CNN 多尺度特征、解耦 anchor-free head 和标准 NMS，在五种规模提供检测、实例分割、人体姿态、旋转框、分类 25 个任务模型，另发布五个 Objects365 预训练检测器；模型代码和权重标注 Apache-2.0。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CNN | Convolutional Neural Network | 卷积视觉骨干 |
| CSP-PAFPN | Cross Stage Partial Path Aggregation Feature Pyramid Network | 多尺度特征融合 |
| NMS | Non-Maximum Suppression | 测试后处理抑制重叠框 |
| OBB | Oriented Bounding Box | 带方向旋转边界框 |
| AP/mAP | Average Precision / mean Average Precision | 平均精度及按类平均 |
| MuAdamW | Muon + AdamW | 矩阵正交更新与 AdamW 的混合优化器 |
| TRT | TensorRT | GPU 推理优化及执行环境 |
| RF100-VL | Roboflow 100 Vision-Language | 100个检测微调数据集组成的基准 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Xuban Ceccon（LibreYOLO 维护者，独立项目） |
| 发布 | 2026-12（技术文章），[软件存档 DOI](https://doi.org/10.5281/zenodo.25725781)；作者正式技术报告/arXiv 尚待发布 |
| 固定版本 | [47873d71](https://github.com/LibreYOLO/libreyolo26/tree/47873d71d1b95d3c06532a5bb1ac725984bb1e7c)，2026-12-28 |
| 生产接口 | [LibreYOLO 主库](https://github.com/LibreYOLO/libreyolo) v1.10.0+（MIT，包含各族不同许可代码） |
| 权重 | [HF LibreYOLO](https://huggingface.co/LibreYOLO) 30 个公开仓：25 成品 +5 obj365 预训练 |
| 许可证 | 家族仓源代码与30个权重仓均 Apache-2.0，NOTICE 与上游数据/预训练权重约束分别核对 |

## 为什么重要

相同 YOLO 命名不等于同一代码、任务或许可。机器人落地还要检查推理链的全时延、目标域下鲁棒性和权重上游来源。LibreYOLO26 给出了可运行研究实现、生产接口和原始基准记录，比单张营销图更便于核对；但不能因开源标签跳过数据权利及机载实测。

## 核心原理与流程总览

```mermaid
flowchart LR
  A["RGB 输入"] --> B["HGNetv2 backbone 多尺度 P2-P5"]
  B --> C["CSP-PAFPN neck / 部分 attention"]
  C --> D["解耦 anchor-free head"]
  D --> E["框及分数 / mask / keypoint / angle"]
  E --> F["任务后处理与 NMS"]
  B --> G["分类 head，无 neck"]
  G --> H["类别概率"]
```

- Detection 直接预测框，与 Ultralytics YOLO26 的端到端可选 NMS-free 路线不同；分割使用 mask head，pose 可解码17人类关键点，OBB增加角度，分类从骨干直接接 head。
- 检测、分割、pose 输入常用640，OBB1024，分类224；并非所有任务共享同一个权重或模型时延。
- COCO/DOTA 模型继承 D-FINE Objects365 血统的 HGNetv2、完整检测器在 Objects365 v2 预训练后逐任务微调；分类从 timm/PaddleClas ImageNet 起始。MuAdamW 混合 Muon 与 AdamW。训练算法和 benchmark 条件见原始归档。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 用户
  participant C as ly26.__main__
  participant Y as config.read_config / load_config
  participant T as core.main / tasks.train_cls.main
  participant B as benchmarks.export.load
  participant W as CleanExportWrapper
  participant N as TensorRT / t4.py
  U->>C: YAML 与 key=value
  C->>Y: 按任务读取配置
  Y-->>C: 任务与设置
  C->>T: 训练入口 / checkpoint
  U->>B: 已有 pt 权重
  B->>W: checkpoint 重建与导出包装
  W-->>U: ONNX 图，含模型解码不含 NMS
  U->>N: 构建 engine 并计时
  N-->>U: 批1 FP16 模型耗时
```

此图对应固定研究源码的 CLI 和独立基准导出入口；cls 分支用独立 builder（不走 CleanExportWrapper）。用户也可通过主库 LibreYOLO(model.pt) 预测、训练及导出。已实际加载25份任务配置和检查31份 Python 文件 AST，未运行 PyTorch forward 或 GPU 验证。

## 实验与评测

作者报告（固定权重，T4 仅网络与解码）：

| 规模 | COCO box AP50:95 | Params/M | T4 ms |
|---|---:|---:|---:|
| n | 41.78 | 3.38 | 1.798 |
| s | 50.69 | 9.18 | 3.781 |
| m | 52.38 | 12.37 | 4.700 |
| l | 55.97 | 31.39 | 8.545 |
| xl | 57.71 | 55.18 | 13.997 |

n 的 1.8 ms 与 xl 的 57.7 AP 来自不同模型，不能合成一个精度速度点。xl-seg 掩码49.52 AP、xl-pose keypoint72.38 AP（COCO），xl-obb rotated43.33 AP（DOTA-v1.0，整图缩放1024），xl-cls ImageNet top1 84.30%；不同任务与指标不可直接横比。

- COCO val2017 5,000 图，FP16；COCO accuracy 评测含置信/NMS，时延却 **不含 NMS、图像读取**。Pose 计时只解码20人候选，主库导出默认300，更慢。T4 Modal/TensorRT10.9.0.34，batch1，300 runs median 两轮均值，以 YOLOv8m 6.787 ms 校准；不能推算机器人实际闭环帧率。质量指数使用 val 选择，有轻微偏置。
- DOTA 458 张整图不切块；其他 OBB 族使用 Ultralytics FP32 测（本家 FP16），其他族准确率多引用原方；pose 的 Ultralytics 协议仅 2,346 张有标注人图，与全 5,000 图不完全同口径。

### RF100-VL（100 个检测微调数据集）

| n/s/m/l/xl-x | LibreYOLO26 | Ultralytics YOLO26 | YOLO11 |
|---|---:|---:|---:|
| n | 57.72 | 52.0 | 55.3 |
| s | 59.71 | 57.0 | 56.2 |
| m | 60.19 | 58.7 | 56.5 |
| l | 60.91 | 59.3 | 56.5 |
| xl/x | 61.33 | 60.0 | 56.2 |

30/30 模型卡与 LICENSE 核对见[权重来源](../../sources/models/libreyolo26-hf.md)。RF100-VL 的 500 个逐数据集 mAP 数值已复算，各规模100个等权均值；作者一套配方 100epochs、batch16、640、seed0、COCO 权重开始，best val 选 checkpoint，在 test 输出 AP50:95。Ultralytics 分数取自 Roboflow 自己的训练设置，并非同配方独立复现；该 fine-tuning 训练脚本未公开。M 与 YOLO26x 数据比较仅 0.19 个百分点（60.19 对60.0），检测基准时延 4.7 对14.478ms，不证明每个微调数据集相同加速。

## 与其他工作对比

[Ultralytics YOLO26](./paper-yolo26-unified-realtime-e2e-vision.md) 提供其原生双头 NMS-free 模式及更多任务，LibreYOLO26 使用独立 HGNetv2 和 NMS。COCO 检测 m 在本家作者图中 52.38 AP，对方报告 53.1：不能宣称全部尺寸/指标 SOTA。另与 [RF-DETR](./rf-detr.md) 比较同域精度、闭环延迟与部署约束，而不是只看作者折线图。

## 工程实践

- 公共入口 `pip install libreyolo`，`LibreYOLO("LibreYOLO26m.pt")`、`model.train(data="dataset.yaml", epochs=100)`、`model.export(format="onnx")`；自行核新环境、训练/权重许可、标注格式、量化和导出任务支持。研究仓训练入口 `python -m ly26 configs/det/m.yaml init_ckpt=... batch=16`。未在本地真实运行这些含模型的命令。
- 机载部署验收先固定相机样本、分辨率、模型大小与后处理，再对同一测试集评估 p50/p99 完整图像采集到检测结果耗时、漏检和误检；不能用1.8ms替代控制链路。
- 使用者应区分源代码、权重和数据权利：家族仓和30权重 LICENSE 均验证为 Apache-2.0；25个非分类权重（包含5个预训练）明确继承 D-FINE Objects365 谱系。D-FINE [官方说明](https://github.com/Peterande/D-FINE) 与[协作者声明](https://github.com/Peterande/D-FINE/issues/357)不将此上游视为已商用清权；[Objects365](https://www.objects365.org/download.html) 标注 academic purpose only、标注/软件/图像许可分别有条件。不能由最终 Apache 标签推断源数据、衍生权重商业分发已获无条件授权；五分类模型为不同 ImageNet 谱系，也应逐产品核查相应条款。

## 结论

**有开放实现与清晰的模型规模选择，但实际收益取决于同域验证、端到端延迟和训练谱系许可。**

1. 区分最小最快的 n 与精度最高的 xl。
2. 25成品之外5预训练独立计数。
3. 在机载真实硬件测完整管线而非单独模型时延。
4. RF100-VL 比较非同配方，谨慎解释小差距。
5. 对每个权重保留具体许可证、NOTICE 和上游训练谱系。

## 局限与风险

- 作者技术报告/arXiv 未发布；当前为软件与公开技术文档，不虚构同行评审论文。
- 无独立真实机器人、T4、Jetson 或 CPU 推理验收。公开基准记录复算不等于复跑，原 RF100-VL 脚本缺失。
- 作者宣传 commercial use/SOTA 并非独立结论；数据和权重上游存在许可风险，需单独核验，非法律意见。
- 目标检测输出不是 6D 物体姿态；单帧 OBB 也不是世界坐标三维几何或机器人闭环可行性。

## 关联页面

- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 对照二维检测、分割和机载延迟的选型指标。
- [目标检测](../methods/object-detection.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- [Ultralytics YOLO26](./paper-yolo26-unified-realtime-e2e-vision.md)
- [RF-DETR](./rf-detr.md)
- [人形足球感知与控制](../tasks/humanoid-soccer.md)
- [人形足球纵深 Stage 2](../../roadmap/depth-humanoid-soccer.md)

## 参考来源

- [官方发布与使用手册核对](../../sources/sites/libreyolo26-project.md)
- [研究代码、基准与独立复算归档](../../sources/repos/libreyolo26.md)
- [30 个模型卡和权重许可核查](../../sources/models/libreyolo26-hf.md)

## 推荐继续阅读

- [官方模型页](https://www.libreyolo.com/docs/models/libreyolo26)
- [benchmark 方法](https://github.com/LibreYOLO/libreyolo26/blob/47873d71d1b95d3c06532a5bb1ac725984bb1e7c/benchmarks/README.md)
- [Zenodo 软件记录](https://doi.org/10.5281/zenodo.25725781)
