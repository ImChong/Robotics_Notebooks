---
type: entity
status: complete
project_id: repo-ahmednull-l2cs-net
updated: '2026-12-10'
tags:
- repo
- github
summary: Ahmednull/L2CS-Net 的独立仓库级详情；基于 PyTorch 的视线方向（yaw/pitch）分箱分类与回归估计实现，涵盖模型结构、Pipeline 推理流程、训练评测脚本与核对边界。
code: https://github.com/Ahmednull/L2CS-Net
repository_owner: Ahmednull
original:
- ../../sources/repos/repo-ahmednull-l2cs-net.md
sources:
- ../../sources/repos/repo-ahmednull-l2cs-net.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# L2CS-Net 仓库详情 | Ahmednull/L2CS-Net

## 一句话定义

`Ahmednull/L2CS-Net` 是三维视线估计与跟踪模型 L2CS-Net 的官方 PyTorch 实现，通过将偏航角（yaw）与俯仰角（pitch）分别建模为离散分箱分类与连续期望回归任务来预测人眼注视方向。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| L2CS | Learning to Predict Gaze with Classification and Regression | 仓库同名网络，对 yaw 与 pitch 同时施加离散分箱交叉熵与连续回归损失 |
| FOV / Gaze | Field of View / Gaze Vector | 视线方向角（`pitch`、`yaw`），用于人机交互注意力估计 |
| FPS | Frames Per Second | `demo.py` 在实时摄像头推理画面上叠加显示的帧率指标 |
| MSE | Mean Squared Error | 训练阶段用于连续角度回归支路的均方误差损失项 |

## 为什么重要

在人机协同、社交导航与驾驶员/操作员意图理解场景中，直接从普通 RGB 人脸图像估计注视方向无需专用眼动仪。该仓库以标准 `pyproject.toml` 封装 `l2cs` 包，集成 `RetinaFace` 人脸检测与 `ResNet` 多规格骨干网络，并在同一代码库中提供实时摄像头演示以及 `MPIIGaze` 留一受试者（leave-one-out）、`Gaze360` 训练评测全流程。

## 核心机制与资料入口

- **双分支离散-连续角度预测（`l2cs/model.py`）**：`L2CS` 继承 `nn.Module`，在卷积骨干与全局平均池化后接出两个独立全连接头 `fc_yaw_gaze` 与 `fc_pitch_gaze`，默认输出 `num_bins = 90` 个离散区间（对应 $[-180^\circ, 180^\circ)$ 每 $4^\circ$ 一档）。
- **推理流水线（`l2cs/pipeline.py`、`demo.py`）**：`Pipeline` 在初始化时通过 `getArch(arch, 90)` 加载模型权重并按需初始化 `RetinaFace` 检测器；`step(frame)` 对置信度高于 `confidence_threshold` 的人脸框裁剪并缩放到 `224x224`（送入 `prep_input_numpy` 时进一步 `Resize(448)` 并做 ImageNet 标准化），经 `softmax` 概率加权求和还原为连续角度（再转为弧度），封装为 `GazeResultContainer`（含 `pitch`、`yaw`、`bboxes`、`landmarks`、`scores`）。
- **训练与评测入口（`train.py`、`test.py`、`leave_one_out_eval.py`）**：`l2cs/datasets.py` 实现 `Gaze360` 与 `Mpiigaze` 数据集加载器，按设定角度阈值过滤样本并生成分箱标签与连续角度标签；训练时通过 `--alpha` 调节回归损失权重。

### 项目流程

```mermaid
flowchart LR
    Cam["输入 RGB 帧 (摄像头 / 数据集)"] -->|"RetinaFace (置信度过滤)"| Crop["人脸裁剪与预处理 (224x224 -> 448x448)"]
    Crop -->|"L2CS 骨干网络"| Heads["双分类头 (fc_yaw_gaze / fc_pitch_gaze, 90 bins)"]
    Heads -->|"Softmax + 加权期望"| Angle["连续视线角 pitch / yaw (rad)"]
    Angle -->|"render()"| Vis["GazeResultContainer 与可视化叠加"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "demo.py (__main__)"
    participant Pipe as "Pipeline (l2cs/pipeline.py)"
    participant Det as "RetinaFace (face_detection)"
    participant Net as "L2CS (l2cs/model.py)"
    participant Vis as "render() (l2cs/vis.py)"

    CLI->>Pipe: Pipeline(weights, arch="ResNet50", device)
    Pipe->>Net: getArch(arch, 90) 并 load_state_dict()
    Pipe->>Det: 初始化 RetinaFace 人脸检测器
    loop 逐帧读取摄像头 VideoCapture
        CLI->>Pipe: step(frame)
        Pipe->>Det: detector(frame) 检测人脸框与关键点
        Pipe->>Pipe: 裁剪 BGR->RGB、缩放并调用 predict_gaze()
        Pipe->>Net: model(img)
        Net-->>Pipe: 返回 logits (gaze_pitch, gaze_yaw)
        Pipe->>Pipe: Softmax 后按 idx_tensor*4-180 求连续角并转弧度
        Pipe-->>CLI: 返回 GazeResultContainer
        CLI->>Vis: render(frame, results) 绘制注视箭头
    end
```

*图依据：`demo.py`、`l2cs/pipeline.py`、`l2cs/model.py` 与 `l2cs/utils.py`。*

## 工程实践

- **权重与输入边界**：仓库不包含预训练 `.pkl` 权重与原始数据集，需按 `README.md` 指引下载至 `models/` 或 `datasets/`；`demo.py` 中注释掉了 `args.snapshot` 传参，默认硬编码读取 `models/L2CSNet_gaze360.pkl` 与 `arch='ResNet50'`，自定义权重或骨干时需留意传参覆盖。
- **检测器依赖**：`pyproject.toml` 直接通过 Git URL 依赖 `elliottzheng/face-detection`，离线环境安装需提前准备该依赖包；在无头/无人脸场景下调用 `Pipeline.step()` 时，代码注释显示当 `faces` 为非空但全被阈值过滤时，`np.stack(face_imgs)` 存在空列表边界风险。
- **训练细节**：`train.py` 针对 `Gaze360` 和 `Mpiigaze` 将各阶段 `bn` 层显式置为 `eval()` 并分组优化参数，不同数据集的标签列索引不同（`Gaze360` 取第 5 列，`Mpiigaze` 取第 7 列）。

## 局限

- 本页基于固定提交 `a4d8f7fa5436` 的源码与配置文件静态核对，未下载权重或数据集运行 `train.py`、`test.py` 与 `demo.py`，未实测 FPS 或角度误差。
- 仓库采用 MIT 许可证，但外链下载的 `Gaze360` / `MPIIFaceGaze` 数据集受各自原数据集许可协议约束，商用前需单独核查。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/Ahmednull/L2CS-Net)
- [核对的 README](https://github.com/Ahmednull/L2CS-Net/blob/a4d8f7fa5436a2b2b9f088471623b552a85811bd/README.md)
- [l2cs/pipeline.py](https://github.com/Ahmednull/L2CS-Net/blob/a4d8f7fa5436a2b2b9f088471623b552a85811bd/l2cs/pipeline.py)
- [l2cs/model.py](https://github.com/Ahmednull/L2CS-Net/blob/a4d8f7fa5436a2b2b9f088471623b552a85811bd/l2cs/model.py)
- [demo.py](https://github.com/Ahmednull/L2CS-Net/blob/a4d8f7fa5436a2b2b9f088471623b552a85811bd/demo.py)
- [档案与版本信息](../../sources/repos/repo-ahmednull-l2cs-net.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
