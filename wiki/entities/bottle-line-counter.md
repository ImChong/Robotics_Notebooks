---
type: entity
project_id: bottle-line-counter
title: "Bottle Line Counter：4,422 B CNN 与整数启发式产线计数"
project: https://github.com/tsuyoshi-otake/bottle-line-counter
code: https://github.com/tsuyoshi-otake/bottle-line-counter
weights: https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/v0.3.0/cnn_dense4.bin
repository_owner: tsuyoshi-otake
authors: [Tsuyoshi Otake]
tags: [computer-vision, object-detection, heuristic-learning, model-compression, edge-computing, tracking]
status: complete
updated: 2027-01-02
summary: "单固定相机透明瓶计数演示：4,422 B INT4 存储 CNN 与学习16项像素差规则的整数 C 方案，同一录像104采样帧均4/4；双核 ESP 模拟时间缩短约256倍，非真实板卡或跨线精度。"
sources:
  - ../../sources/repos/bottle-line-counter.md
original:
  - ../../sources/repos/bottle-line-counter.md
related:
  - ../methods/object-detection.md
  - ../methods/robot-visual-perception.md
  - ../methods/yolo26-edge-model-optimization.md
  - ./beating-neural-nets-with-code.md
  - ./roboflow-trackers.md
---

# Bottle Line Counter｜固定相机小模型与整数启发式产线计数

## 一句话定义

针对一条固定输送线，把视觉位置、ID 追踪和带方向/迟滞的越线事件连接起来，对比 4,422 字节量化存储 CNN 和由标注学习 16 项像素差规则、在 ESP32 模拟器执行的轻量 C 实现。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CNN | Convolutional Neural Network | Dense4 卷积检测器 |
| ROI | Region of Interest | 固定相机目标区域 |
| NMS | Non-Maximum Suppression | 重叠候选去重 |
| IoU | Intersection over Union | 检测框与追踪匹配 |
| QAT | Quantization-Aware Training | 量化感知训练 |
| MOT | Multi-Object Tracking | 多目标跟踪 |
| BSS | Block Started by Symbol | 零初始化静态内存区 |
| FPS | Frames Per Second | 必须区分虚拟计时倒数与完整实际设备速率 |

## 核心信息

| 项 | 内容 |
|---|---|
| 项目/维护者 | Tsuyoshi Otake（仓库与 LICENSE 署名；未见机构信息） |
| 固定版本 | [4781743f](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/4781743f2be7cd49b927f7ad9b965cf567054e7e)，2027-01-02 JST |
| 公开代码与产物 | [Dense4 v0.3.0](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/v0.3.0)、[启发式 v0.1.0](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/heuristic-v0.1.0)、[S3](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/esp32s3-v0.1.0)、[P4](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/esp32p4-v0.2.0) |
| 许可 | 项目自研代码与模型 MIT；演示图像/标注原素材 CC BY 3.0，其他静态图另有 CC BY-SA 条件，SDK 与依赖另外核对 |

## 为什么重要

固定工位中，任务、视角、颜色及背景先验可替代昂贵通用感知的一部分。该项目给出有限任务下的可比较实验，而不是“4 KB 网络适用于任意工厂”：代码、模型、内存、采集、处理时延和计数准确率必须分别核算；尤其检测框抖动与重复 ID 会让检测 AP 很高的系统仍产生错计。学习一个小规则不是在运行时让 Agent 操纵设备。

## 核心机制：检测到事件

```mermaid
flowchart LR
    V["固定相机录像 / 时间戳"] --> ROI["裁剪并缩放至 512×192"]
    ROI --> D["Dense4：INT4 文件解包 FP32 / 检测框"]
    ROI --> L["左侧红盖：RGB 色差"]
    ROI --> R["右侧瓶颈：16 项像素差规则"]
    L --> H["两核同步 / 合并候选框"]
    R --> H
    D --> T["MotionTracker：双阈值关联"]
    H --> S["finish：有界关联 / 轨迹"]
    T --> C["LineCounter：有方向的越线与迟滞"]
    S --> C2["整数插值 / 方向 / 计数状态"]
    C --> O["事件时刻 / 确认时刻 / 累计"]
    C2 --> O
```

### Dense4 路径

训练同场景教师后蒸馏，量化感知训练并在校正区间按事件 F1 等指标选阈值。512×192 输入经小型 CNN、多尺度融合后在 64×24 格上预测中心分数、偏移和宽高。卷积权重对称 INT4 打包但运行时展开 FP32；模型头与校验 98 B、6,860 权重 3,430 B、通道缩放 492 B、FP16 归一化与偏置 402 B，合计 4,422 B。展开参数 28,244 B，尚不含工作缓冲和通用推理代码。

PC 的 MotionTracker 利用预测中心、IoU、尺寸及匈牙利匹配，高置信候选建立轨迹，低置信仅补已确认轨迹；lost 预测不直接计数。LineCounter 基于实际观测中心，右侧过了上阈值预备，穿越计数线插值事件时刻，到左侧下阈值确认；短暂 ID 变化尝试按时间与距离协调，失踪大于 0.8 秒清除未确认状态。配置在原视频 x=652.80 px，右/左两侧 661.44/644.16 px，线有效 y=270–972 px。例：ID12 在 10.033 s 插值穿越，10.20 s 才增加累计，事件时间不等于确认时间。

### 整数 Heuristic 路径

保持固定视角和瓶盖色，依据 29 帧/116 框的标签，从 6,144 组候选逐次选择 16 组绿通道相对像素及阈值，用 6 帧/22 框校正；右侧 97 个候选点比较 16 项、通过≥11 项，左侧 300 列×10 采样点检测红盖颜色。搜索和检测规则不使用神经网络输出（已人工复核的旧标注来源含 YOLOX-S 候选）；源自启发式学习思想而不是照搬原文章实现。两个 worker 分工、同步后合并候选，以固定透视规则构框。最大 12 框/12 轨迹，1 s 失踪阈值，x≥661.5 预备、x=652.8 插值穿越、x≤644.1 且交点 y∈[270,972] 时确认一次。方向、迟滞、ID 状态用于避免停顿/晃动误计；不保证跨长期遮挡的身份关联。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as run_video.py
    participant Det as Tiny5kDetector
    participant P as VideoProcessor
    participant M as MotionTracker
    participant L as LineCounter
    CLI->>P: 解析配置和输入录像
    P->>Det: 加载压缩权重并解包
    loop 每帧
        P->>Det: predict 裁剪输入
        Det-->>P: Nx5 边界框候选
        P->>M: update 候选和采样时刻
        M-->>P: ID 与 observed / confirmed
        P->>L: update 轨迹和采样时刻
        L-->>P: 事件及累计计数
    end
    P-->>CLI: JSON / CSV 及可选视频
```

```mermaid
sequenceDiagram
    participant App as app_main
    participant W as step 调度
    participant L as scan RGB 左
    participant R as scan 绿通道右
    participant F as finish
    loop 每 200ms 原视频采样时刻
        App->>W: 映射 512×192 planar RGB 帧
        par worker 0
            W->>L: scan(rgb,0)
        and worker 1
            W->>R: scan(rgb,1)
        end
        W->>F: 同步并合并候选
        F->>F: 轨迹关联 / 迟滞越线
        F-->>App: 结果与事件
        App->>App: 解除映射再输出 UART
    end
```

## 实验与适用边界

| 条件（均为作者原始记录） | Dense4 | Heuristic |
|---|---:|---:|
| ESP32-S3 双核模拟器 | 65.978 ms/帧 | 0.2574 ms/帧（256.3×） |
| ESP32-P4 双核模拟器 | 39.504 ms/帧 | 0.1539 ms/帧（256.7×） |
| 同一录像 104 帧 5 Hz 越线事件 | 4/4 | 4/4 |
| 16 个带标注采样帧/44 框，带 ID 框 F1 | 0.916 | 0.966 |
| 未用于规则选择的后段 7 帧/9 框，带 ID 框 F1 | 0.714 | 0.824 |
| 下移 16 px 的变换录像计数 | 0/4 | 0/4 |
| 灰度变换录像计数 | 4/4 | 0/4 |

计时用 Espressif ESP Emulator 1.7.0，S3 240 MHz/P4 400 MHz；104 个相同预处理输入每 5 原帧采一张，4 次记录不是独立数据。只计算映射、检测、关联、计数、解除映射的虚拟时间，不含相机采集、解码、裁切缩放、绘图、日志、初始化。两法第 2 次计数同为原视频 10.20 秒确认，说明单步变快不意味着观测更新时间改变。

PC 单线程 Dense4 在 Xeon Platinum 8573C 100 帧平均 14.09 ms/70.97 FPS（不含视频解码、绘图及压缩输出）；同录像全 517 帧 4/4，对比 OpenCV 背景差分预测 10 个事件（2 漏报、8 误报、事件 F1 0.286）。独立拍摄条件的 8 张静态照片 90 个正样本框中 Dense4 检出 0 个。不能从四个瓶子和同一录像的时间切分得出实际生产线 99% 精度或通用部署结论。

## 工程实践

- 先按原 [训练及验证文档](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/4781743f2be7cd49b927f7ad9b965cf567054e7e/docs/training.md) 获取模型与视频，已准备离线依赖/模型/原片才可无网运行。SDK、工具与素材分别按许可使用。PC `python scripts/setup_demo.py` 后 `python scripts/run_video.py`，或 `python -m backend.main` 查看网页本地分析；不需要 Torch/ONNX Runtime 做常规推理。
- 选规则或小 CNN 时分开统计模型磁盘体积、展开参数/峰值 RAM、程序 flash 和实际端到端延迟。启发式 4,596 B 是单 C 源文件大小，目标四文件编译版加载段 1,460/1,540 B，BSS 2,936 B，计时应用 148,112/171,696 B；一帧 RGB 本身 294,912 B。不同统计范围不能直接比较字节数。
- 在新产线重新采样独立日期/相机/瓶型/盖色，按视频与物理实例划分训练和留出集；同时检查计数 precision/recall、重复、漏计、ID 切换、事件插值误差、确认迟滞时间、端到端 P95/P99 和最大连续掉帧。在实际板卡上单独做采集、传输、预处理、检测、跟踪、输出的计时与内存测试，不将专用回放镜像烧写实机。
- 本次核验：release 模型 SHA-256 匹配台账，原 codec 解包符合 28,244 B；C 行为测试 9/9；77 Python AST 通过；S3/P4 保存日志校验通过，独立重算 1,664 个时间记录与全部回放越线事件；原 verifier 的时延 JSON/CSV 完全一致，全部非 sparse MOT 准确率一致。因本地缺 TrackEval，MOTA/IDF1/HOTA 为空，原 accuracy.json 整体比对未通过。未重跑模型训练、ESP 模拟器/板卡及原视频处理，不宣称实机吞吐复现。

## 局限与风险

- 同一视频四个物理实例在各时间切分中仍可出现，训练/验证/测试非实例或采集独立；作者单一助手标注非双人复核。
- 变换录像中的失败彰显位置、颜色及透视依赖，不能把阈值调优后的 4/4 推广到未见线体。
- 速度数值为预处理后回放虚拟时钟下的处理时间，真实传感器、硬件、功耗与控制回路未验证。
- 固定容量及 32 位有符号毫秒时钟，对全天连续计数需另外处理时钟回绕、状态重置、场景异常和遮挡后的身份歧义。
- 代码与权重采用 MIT，源录像、截图和标注仍按 CC BY 3.0，其他静态图、第三方软件按其原条件。

## 关联页面

- [目标检测](../methods/object-detection.md) · [机器人视觉感知](../methods/robot-visual-perception.md)
- [边缘部署与模型压缩](../methods/yolo26-edge-model-optimization.md)
- [Beating Neural Nets with Code](./beating-neural-nets-with-code.md) — 规则搜索思想来源
- [Roboflow Trackers](./roboflow-trackers.md)
- [模型架构纵深路线 Stage 5](../../roadmap/depth-model-architecture.md#d12-budget)

## 参考来源

- [官方仓库与版本固定的原始资料归档](../../sources/repos/bottle-line-counter.md)
- [完整启发式实验报告与原始数据](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/4781743f2be7cd49b927f7ad9b965cf567054e7e/firmware/heuristic)

## 推荐继续阅读

先理解目标检测和时间戳关联，再复现迟滞计数单元测试；用留出整段视频的计数与延时曲线决定是否需要神经网络，而不是按模型字节数直接选型。
