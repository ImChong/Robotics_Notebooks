---
type: entity
project_id: vaic
doi: "10.1145/3829340.3842338"
venue: "ACM SIGGRAPH Asia 2026 Conference Papers"
project: https://siplab.org/projects/VAIC
code: https://github.com/eth-siplab/VAIC
status: complete
updated: 2026-12-12
tags: [paper, imu, calibration, motion-capture, sensor-fusion]
original:
  - ../../sources/papers/vaic_siggraph_asia_2026.md
sources:
  - ../../sources/papers/vaic_siggraph_asia_2026.md
  - ../../sources/repos/eth-siplab-vaic.md
related:
  - ../concepts/imu-principles-algorithms-camera-sync.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/whole-body-motion-tracking.md
summary: "ETH Zürich 的 VAIC 用一段单目人体视频与同步 IMU 流定位传感器，并估计安装旋转和世界系对齐，用于人体惯性动捕冷启动。"
---

# VAIC：从单段视频标定身体佩戴的 IMU | Vision-Aided IMU Calibrator: Robust On-body IMU Calibration from a Single Video

Dominik Hollidt、Christian Holz（ETH Zürich SIPLAB）；ACM SIGGRAPH Asia 2026。

## 一句话定义

用一段有充分动作变化的单目视频和同步的多路 IMU 姿态、加速度，估计每个传感器的身体位置、安装旋转和参考系到共同世界系的旋转。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IMU | Inertial Measurement Unit | 惯性测量单元 |
| SMPL | Skinned Multi-Person Linear Model | 用于表示形状、骨架和动作的人体网格 |
| HMR | Human Mesh Recovery | 从视频恢复人体网格运动 |
| LM | Levenberg–Marquardt | 求解非线性最小二乘的算法 |

## 为什么重要

站成 T 字时，身体和传感器几乎不动，安装误差与参考系的航向偏差不容易区分。VAIC 用动态视频作为外部参照，不需要指定标定姿势、手工登记安装位置或以磁北固定航向。采集仍要求**视频和 IMU 时间对齐**，且安装要相对稳定。

## 核心机制

1. 论文用 PromptHMR 恢复人体网格；在约 372 个候选顶点合成姿态和加速度，以预测不同位置的传感器应看到什么。
2. 对每个候选顶点与真实 IMU 做非线性最小二乘，用相对旋转、局部加速度和贴合身体表面的安装先验评分。先验惩罚绕皮肤切平面的倾斜，不要求传感器有固定的面内转角。
3. 匈牙利算法在全部传感器间做一对一顶点分配，对匹配后的逐帧旋转求几何均值，得到 IMU 自身参考系到共享世界系的对齐。这里的世界系由视觉侧定义，不提供绝对地理航向。

```mermaid
flowchart TD
    A["同步单目视频"] --> B["人体网格运动与候选点惯性信号"]
    C["多路 IMU 姿态和加速度"] --> D["逐传感器与候选点拟合"]
    B --> D
    D --> E["匹配代价矩阵与安装旋转"]
    E --> F["一对一顶点分配"]
    F --> G["旋转均值对齐各自参考系"]
    G --> H["位置、安装旋转、世界系对齐"]
```

## 工程实践、评测与局限

| TotalCapture：13 个 IMU | 骨段分配准确率 | 位置误差（表 1） | 端到端顶点姿态角误差 |
|---|---:|---:|---:|
| 10 秒 | 95.5% | 6.0 cm | 16.6° |
| 20 秒 | 95.9% | 5.8 cm | 15.8° |
| 30 秒 | 95.0% | 6.2 cm | 15.5° |

- 骨段准确率不是精确顶点命中率。论文 §5.1 将位置指标称为 RMSE；官方脚本对每个匹配算模板顶点欧氏距离，再报告均值和标准差。表中不把它解释成世界坐标中实时追踪误差。
- DS_VAIC 是另一组已知 6 个 IMU 位置的评测。原文表 3 以 20 秒输入得到顶点姿态误差 17.4°，N-Pose→T-Pose 对照为 20.5°。下游 PIP 关节角误差为 21.57°，相同 PIP 使用 T-Pose 为 31.83°；这是不同于顶点姿态误差的指标。
- **10 秒是录制窗口，不是端到端耗时。** 作者在 RTX 4090 上报告：人体网格已经拿到后，10 秒输入约需 7.1 秒处理；按论文使用的 PromptHMR 算上视频恢复约 126 秒。
- 静态或对称动作、严重遮挡、离开画面和不贴合的安装都可能让匹配变差。单次标定不持续修正航向漂移或传感器滑移。公开基准代码不含任意视频与日志的一键采集入口。

## 与其他标定方法对比

- **静态 T-Pose：** 不用相机，但需要指定姿势和可靠的全局参考。TotalCapture 固定位置对比（表 7）中，VAIC 10 秒把安装角误差从 18.5° 降到 14.0°、顶点姿态角误差从 16.3° 降到 15.3°；全局参考系角误差反而从 8.6° 增到 11.4°。这三项不应合并成「全部更准」。
- **TIC 持续标定：** 论文表 2 的六传感器对比中，TIC 直接接未标定输入时顶点姿态角误差为 92.4°，由 VAIC 10 秒初始化后为 12.6°。VAIC 解决冷启动，TIC 可以接续处理长时间采集；该对比使用已知传感器位置。

## 结论

VAIC 适合作为人体惯性动捕的动态冷启动标定；在工程上应分别验收采集、标定和下游姿态输出。

- 采集时先同步视频和惯性数据，拍到有辨识度的多方向肢体运动。
- 查指标先确认窗口长度、是否预先知道传感器位置，以及比较的是位置、顶点姿态还是关节角。
- 复现先使用作者预估的人体网格跑公开基准，再集成自己的视觉前端和数据格式；机器人动作重定向属于下游阶段。

## 源码运行时序图

按[固定提交](https://github.com/eth-siplab/VAIC/tree/7a4521fd7e3d08a12821269b09162367d50d3007)静态核对。公开的基准入口读取预先生成的视觉估计，不在 `preprocess.py` 里运行 PromptHMR。

```mermaid
sequenceDiagram
    participant P as preprocess.py
    participant D as HDF5 数据集
    participant C as calibrate.py
    participant V as vaic 求解器
    participant E as evaluate.py
    P->>D: 整理传感器、预估人体网格与评测真值
    C->>D: 读取并筛选标定窗口
    C->>V: 合成顶点惯性输入并求解安装旋转
    V-->>C: 分配顶点并返回世界系旋转
    C->>D: 写入独立的标定结果文件
    E->>D: 读取结果与评测真值
    E-->>E: 汇总并写入 metrics.json
```

## 关联页面

- [IMU 原理、算法与摄像头时间同步](../concepts/imu-principles-algorithms-camera-sync.md)：时间对齐和坐标系旋转是两项独立的问题。
- [机器人动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)：标定后的人体姿态可作上游输入，不能直接当作机器人关节轨迹。
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)：机器人如何跟踪重定向之后的参考动作，不属于 VAIC 论文评测。

## 推荐继续阅读

先看原文算法 1 和表 1；有意复现时再看附录 B.3 的时延拆分与官方 README 的数据和模型许可。

## 参考来源

- [作者版论文 PDF](https://static.siplab.org/papers/siggraphasia2026-vaic.pdf) · [ACM DOI](https://doi.org/10.1145/3829340.3842338) · [ETH 项目主页](https://siplab.org/projects/VAIC)
- [原文通读记录](../../sources/papers/vaic_siggraph_asia_2026.md) · [固定源码核对](../../sources/repos/eth-siplab-vaic.md)
