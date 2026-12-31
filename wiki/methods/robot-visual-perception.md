---
type: method
tags: [vision, robotics, perception]
status: complete
updated: 2026-12-31
summary: "把视觉观测转换为机器人可使用的对象、空间或场景信息。"
sources:
  - ../../sources/sites/methods-primary-robot-visual-perception-2026-11-26.md
original:
  - ../../sources/sites/methods-primary-robot-visual-perception-2026-11-26.md
related:
  - ../entities/xeevision-1-9b.md
  - ../entities/openhd.md
  - ../entities/paper-uspace.md
  - ../entities/paper-wildtrack3d.md
  - ../entities/paper-egoprobe.md
  - ../entities/paper-c4rt.md
  - ../concepts/perception-coordinate-postprocessing.md
  - visual-representation-learning.md
  - ../queries/robot-perception-stack-selection-loop.md
---

# Robot Visual Perception · 机器人视觉感知流程

## 一句话定义

把视觉观测转换为机器人可使用的对象、空间或场景信息。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB-D | Red Green Blue and Depth | 给像素颜色配套深度观测 |
| TF | Transform | 将光学坐标下的估计变换到任务坐标 |
| ROI | Region of Interest | 图像裁剪区域，影响像素坐标和投影参数 |

## 为什么重要

检测框、分割掩码或置信分数本身不能直接成为机器人目标。闭环需要把感知结果变成带参考坐标系、采样时间和有效性信息的几何量。

例如 [C4RT](../entities/paper-c4rt.md) 能生成并跟踪物体隐藏表面，但不可把模型补全当作测量值；需另行验证尺度、碰撞与执行时延。

## 主要技术路线（核心机制）

1. 首先将图像与匹配的 `CameraInfo` 对齐。区分原始图像内参 K 和畸变 D、立体校正 R 与校正图像的投影矩阵 P；分辨率、裁切和校正模式变化后，不能沿用旧像素标定。
2. RGB-D 案例：把检测或分割结果投回校正像素，剔除无效深度，按深度语义恢复光学坐标点。像素投影本身只给视线；无深度、无其他几何约束时不能恢复度量位置。用图像采样时刻的变换把结果送入机器人基座或任务坐标系。

### 流程总览

```mermaid
flowchart LR
  img["图像与 CameraInfo 对齐"]
  infer["检测或分割"]
  pix["校正像素与有效深度"]
  pose["光学坐标的点或位姿"]
  tf["时序变换到任务坐标"]
  validate["检查尺度新鲜度和不确定性"]
  img --> infer --> pix --> pose --> tf --> validate
```

## 工程实践

- 先用已知尺寸、已知相机位姿的板件校验像素重投影与机器人坐标；RGB 与深度不同光心时确认已完成配准。
- 发布位置时附带坐标系、时间戳与有效标记。回放长尾光照、反光、遮挡与运动模糊；分别度量检测错误、空间误差和采集到控制的端到端延迟。

## 局限与风险

单帧高置信检测不构成距离、法向或姿态可靠性。对运动物体，使用当前 TF 配准旧图像会引入随速度增加的误差。

## 关联页面

- [XeeVision-1-9B](../entities/xeevision-1-9b.md) — 编码前时空非均匀采样，当前仅模型卡和演示，需把观测时效与漏检纳入验收。

- [WildTrack3D](../entities/paper-wildtrack3d.md)：跨帧身份与几何记忆解耦，估计三维有向包围盒；不等同物体表面重建或真机操作成功。

- [Spatial Intelligence Handbook](../entities/paper-spatial-intelligence-handbook.md)：从 §2.2/§15.1 区分感知、不可辨识与持续状态；全书尚在选读。

- [BRC](../entities/paper-brc.md)：同一JEPA初始化下视觉适配、接触与完成分层验证；防塌缩指标不能直接预测闭环控制。

- [Stereo_VO](../entities/stereo-vo-twin-vo.md) — 标定双目、PnP 与固定滞后优化。

- [MAGE](../entities/paper-mage.md)：用图中标尺给相对点图定标，并将尺度先验学入单图模型；仍需校准坐标和验证工位尺度。

- [UniFace](../entities/yakhyo-uniface.md)：区分通用分析接口、任务专用模型和实际推理后端。

- [MARS 1.0](../entities/paper-mars-correspondence-segmentation.md)：用正点附近的外观和位置找对应区并生成细粒度单物体 mask；mask 不等于可抓取点或接触模型。

- [SAM1K](../entities/paper-sam1k.md)：看密集视频对象分割中身份关联、遮挡恢复和对象数量的影响。


- [SeeingTouch](../entities/paper-seeingtouch.md)：触觉映射到相机可观测的接触表示；区分任务内评测和跨传感器迁移。

- [Rethinking Active Perception](../entities/paper-rethinking-active-perception.md)：用冻结 VLM 比较先找证据再作答与只看起始视角，分开仿真和真机问答。

- [感知坐标后处理](../concepts/perception-coordinate-postprocessing.md)
- [视觉表征学习](visual-representation-learning.md)
- [机器人感知技术栈选型](../queries/robot-perception-stack-selection-loop.md)

- [openhd](../entities/openhd.md)：远程观察客户端，不是视觉定位或控制策略。
- [Uspace](../entities/paper-uspace.md)：统一因果流式几何输出与空间问答；注意尺度、时延和控制验证不同。

## 参考来源

- [方法一手资料与核对范围](../../sources/sites/methods-primary-robot-visual-perception-2026-11-26.md)

## 推荐继续阅读

- [ROS 2 sensor_msgs CameraInfo](https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/CameraInfo.msg)
- [ROS image_geometry PinholeCameraModel](https://github.com/ros-perception/vision_opencv/blob/rolling/image_geometry/src/pinhole_camera_model.cpp)

## 机器人原生多模态底座

- [Amazon FAR-1](../entities/paper-amazon-far-1.md)：快速路径输出分割及几何信息，复杂任务走离散自回归主干；底座评测不代表闭环策略性能。

- [EgoProbe](../entities/paper-egoprobe.md)：固定提问时刻、对比真实相关事件干扰，分离长程保留与精确事件细节回忆；严格流式和离线前缀分别报告。
