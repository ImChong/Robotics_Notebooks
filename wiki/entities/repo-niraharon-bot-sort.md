---
type: entity
status: complete
project_id: repo-niraharon-bot-sort
updated: '2026-12-10'
tags:
- repo
- github
summary: NirAharon/BoT-SORT 的独立仓库级详情；结合相机运动补偿、改进卡尔曼滤波与 FastReID 外观关联的多目标跟踪框架。
code: https://github.com/NirAharon/BoT-SORT
repository_owner: NirAharon
original:
- ../../sources/repos/repo-niraharon-bot-sort.md
sources:
- ../../sources/repos/repo-niraharon-bot-sort.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# BoT-SORT 仓库详情 | NirAharon/BoT-SORT

## 一句话定义

`NirAharon/BoT-SORT` 是基于 ByteTrack 与 FastReID 构建的开源多目标跟踪（MOT）官方实现，在双阈值检测框关联框架中引入相机运动补偿（GMC）、改进的 `[x, y, w, h]` 卡尔曼滤波状态以及 IoU-ReID 加权最小距离关联。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MOT | Multi-Object Tracking | 多目标跟踪，在视频帧序列中检测目标并维持跨帧一致 ID |
| GMC | Global Motion Compensation | 全局相机运动补偿，用于修正移动相机下预测框位置的背景漂移 |
| ReID | Person Re-Identification | 行人重识别，利用 `FastReIDInterface` 提取外观特征辅助长时遮挡重连 |
| IoU | Intersection over Union | 交并比，衡量预测轨迹框与检测框的空间重叠度 |

## 为什么重要

在移动机器人、车载与手持相机视角下，相机自身平移与旋转会导致传统只靠图像坐标系卡尔曼预测的跟踪器（如 SORT/ByteTrack）频繁丢失目标或发生 ID 切换。`BoT-SORT` 在保持无额外训练推理链路简洁性的同时，用仿射变换 `STrack.multi_gmc` 修正轨迹均值与协方差、用直接估计边界框宽高替代宽高比参数化，并按需融合 FastReID 外观相似度，成为 MOT17/MOT20 与后续多类跟踪器（如 Ultralytics 集成）广泛采用的核心算法基线。

## 核心机制与资料入口

仓库主体由检测器前端（`yolox/`、`yolov7/`）、核心跟踪器（`tracker/`）、外观特征模块（`fast_reid/`）与离线相机运动估计工具（`VideoCameraCorrection/`）组成：

- **双阶段关联与状态预测（`tracker/bot_sort.py`）**：`BoTSORT.update(output_results, img)` 将检测框按 `track_high_thresh`（默认 0.6）与 `track_low_thresh`（默认 0.1）分为高低置信度两档。第一步对活跃及丢失池轨迹（`strack_pool`）先执行卡尔曼预测 `STrack.multi_predict`，再通过 `self.gmc.apply(img, dets)` 估计帧间仿射变换并调用 `STrack.multi_gmc` 补偿位姿均值与协方差；随后融合 IoU 距离与（启用 `--with-reid` 时）`FastReIDInterface` 余弦距离（按 `proximity_thresh` 与 `appearance_thresh` 掩码过滤后取 `np.minimum(ious_dists, emb_dists)`），通过匈牙利线性指派完成首次匹配。第二步对未匹配跟踪轨迹与低置信度检测框再次做 IoU 关联以挽回遮挡目标。
- **多种相机运动补偿实现（`tracker/gmc.py`、`VideoCameraCorrection/main.cpp`）**：Python 端支持 `sparseOptFlow`、`orb`、`ecc` 与读取预计算文件的 `file` 模式；C++ 模块利用 OpenCV `videostab::KeypointBasedMotionEstimator`（GFTT + RANSAC 相似变换）离线生成 `GMC-MOT17-*.txt`。
- **训练、推理与后处理入口（`tools/`、`fast_reid/`）**：`tools/track.py`（YOLOX）与 `tools/track_yolov7.py`（YOLOv7）执行序列跟踪；`tools/demo.py` 支持视频多类别演示；`tools/interpolation.py` 执行轨迹线性插值补全；`fast_reid/tools/train_net.py` 用于微调 MOT17/MOT20 SBS-S50 ReID 模型。

### 项目流程

```mermaid
flowchart LR
    Frames["输入视频 / MOT 图像序列"] --> Det["目标检测 (Predictor)<br/>YOLOX / YOLOv7 输出检测框与分数"]
    Det --> HighLow["置信度分档<br/>高分框 (>0.6) & 低分框 (>0.1)"]
    HighLow --> ReID["可选 FastReIDInterface<br/>提取高分框外观特征"]
    Frames --> GMC["GMC 估计帧间仿射 warp<br/>sparseOptFlow / ORB / ECC / file"]
    GMC --> Assoc1["第一步关联 (BoTSORT.update)<br/>KF 预测 + multi_gmc + min(IoU, ReID)"]
    ReID --> Assoc1
    Assoc1 --> Assoc2["第二步关联<br/>未匹配轨迹 vs 低分检测框 (IoU)"]
    Assoc2 --> Out["更新 Track 状态 & 输出轨迹 txt<br/>可选 tools/interpolation.py"]
```

## 源码运行时序图

以下基于 `tools/track.py` 与 `tracker/bot_sort.py` 展示单帧检测与跟踪更新的核心调用链路：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "python3 tools/track.py"
    participant Pred as "Predictor (YOLOX)"
    participant Tracker as "BoTSORT (tracker/bot_sort.py)"
    participant ReID as "FastReIDInterface"
    participant GMC as "GMC (tracker/gmc.py)"

    CLI->>Pred: "初始化 YOLOX 模型与权重"
    CLI->>Tracker: "BoTSORT(args, frame_rate=args.fps)"
    opt args.with_reid 为真
        Tracker->>ReID: "加载 fast_reid_config 与 fast_reid_weights"
    end
    loop 逐帧遍历图像序列
        CLI->>Pred: "predictor.inference(img_path, timer)"
        Pred-->>CLI: "返回 NMS 后检测框 detections"
        CLI->>Tracker: "tracker.update(detections, raw_img)"
        opt args.with_reid 为真
            Tracker->>ReID: "self.encoder.inference(img, dets)"
        end
        Tracker->>Tracker: "STrack.multi_predict(strack_pool)"
        Tracker->>GMC: "warp = self.gmc.apply(img, dets)"
        Tracker->>Tracker: "STrack.multi_gmc(strack_pool, warp)"
        Tracker->>Tracker: "matching.linear_assignment(dists) + 低分框二次关联"
        Tracker-->>CLI: "返回 online_targets (track_id, tlwh)"
    end
    CLI->>CLI: "写出 MOT 格式结果 .txt"
```

图依据：`tools/track.py`（`main`、`image_track`、`Predictor`）与 `tracker/bot_sort.py`（`BoTSORT`、`STrack`）。

## 工程实践

- **安装顺序与 C++/Cython 编译**：README 基于 `Python 3.7` + `PyTorch 1.11.0+cu113` 测试；执行 `python3 setup.py develop` 编译 `yolox._C` 后，还需额外安装 `pycocotools`、`cython_bbox` 与 `faiss-cpu`/`faiss-gpu`（`requirements.txt` 未直接包含这三项）。
- **相机运动补偿模式选择**：`tools/track.py` 默认 `--cmc-method` 为 `"file"`，用于读取对 MOT17/MOT20 预计算的 `GMC-*.txt`；在自定义视频或机器人实测流上运行（尤其 `tools/demo.py`）时需切换为在线方法（如 `sparseOptFlow` 或 `orb`），否则会找不到预计算文件。
- **检测器与 ReID 权重外置**：仓库不包含 YOLOX/YOLOv7 或 FastReID 预训练权重文件，须按 README 指引下载放入 `pretrained/` 并确保路径与 `--fast-reid-weights` 参数一致；注意 `tools/track.py` 中 `image_track` 直接引用外层变量 `exp` 计算缩放尺度，自定义脚本调用时勿遗漏。

## 局限

- 本页基于提交 `2519854` 的静态源码与文档核对，未配置 MOT17/MOT20 数据集或下载权重实测 MOTA/IDF1/HOTA 指标。
- 本仓库主许可为 MIT（内嵌 `fast_reid` 子目录亦采用其上游许可证），但环境依赖较旧版本包（`onnx==1.8.1`、`onnxruntime==1.8.0` 及 `np.float` 等早期 NumPy 写法在 NumPy 1.24+ 上可能报错，复现需注意版本兼容性）。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/NirAharon/BoT-SORT)
- [核对的 README](https://github.com/NirAharon/BoT-SORT/blob/251985436d6712aaf682aaaf5f71edb4987224bd/README.md)
- [tools/track.py](https://github.com/NirAharon/BoT-SORT/blob/251985436d6712aaf682aaaf5f71edb4987224bd/tools/track.py)
- [tracker/bot_sort.py](https://github.com/NirAharon/BoT-SORT/blob/251985436d6712aaf682aaaf5f71edb4987224bd/tracker/bot_sort.py)
- [VideoCameraCorrection/main.cpp](https://github.com/NirAharon/BoT-SORT/blob/251985436d6712aaf682aaaf5f71edb4987224bd/VideoCameraCorrection/VideoCameraCorrection/main.cpp)
- [档案与版本信息](../../sources/repos/repo-niraharon-bot-sort.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
