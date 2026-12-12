---
type: entity
tags: [paper, low-cost-robotics, computer-vision, manipulation]
status: complete
updated: 2026-12-12
arxiv: "2608.15968"
code: https://github.com/Anirudhpro/4DoF_vision_robotic_pen_sorting
related:
  - ../tasks/manipulation.md
  - ../overview/vla-predict-grasp-9-papers-technology-map.md
original:
  - ../../sources/papers/4dof_pen_sorting_arxiv_2608_15968.md
sources:
  - ../../sources/papers/4dof_pen_sorting_arxiv_2608_15968.md
  - ../../sources/repos/4dof-vision-robotic-pen-sorting.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_vla_predict_grasp_2026-08-24.md
summary: "4-DoF 视觉笔具分拣（arXiv:2608.15968）：约 200 美元 RoArm-M2-S + YOLO11n-OBB + 纠偏扫动补偿缺失腕部自由度；326 动作日志；GitHub 已开源。"
---

# 4-DoF 视觉引导桌面笔具分拣

**Tabletop Pen Manipulation With a Vision-Guided 4-DoF Arm**（[arXiv:2608.15968](https://arxiv.org/abs/2608.15968)，[代码](https://github.com/Anirudhpro/4DoF_vision_robotic_pen_sorting)）展示：在 **固定俯视相机** 下，约 **200 USD** 的 Waveshare RoArm-M2-S 四自由度臂可通过 **感知 + 纠偏扫动** 完成任意朝向笔具的颜色分拣，无需腕部旋转关节。

## 一句话定义

**在结构化任务里，任务化感知与中间动作有时比增加关节更具性价比。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degree of Freedom | 机械臂自由度 |
| OBB | Oriented Bounding Box | 带朝向的检测框 |
| YOLO | You Only Look Once | 实时目标检测族 |
| HSV | Hue Saturation Value | 颜色空间，用于分类 |
| ArUco | Augmented Reality University of Cordoba | 方形 fiducial 标定标记 |

## 为什么重要

- 低成本 4-DoF 臂缺少 **腕旋**，理论上难以对齐任意朝向物体。
- 纳入 [九篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_vla_predict_grasp_2026-08-24.md) 的「硬件约束 + 任务工程」主线。

## 核心信息

| 项 | 内容 |
|----|------|
| **平台** | RoArm-M2-S（4-DoF）；Microsoft LifeCam Cinema 俯视 |
| **检测** | YOLO11n-OBB + HSV 颜色分类 |
| **标定** | 相机内参 + ArUco 外参 |
| **开源** | **已开源**（[GitHub](https://github.com/Anirudhpro/4DoF_vision_robotic_pen_sorting)） |

## 核心原理

单台顶视相机通过 ArUco 配准到工作台，OBB 输出细长物体轴向，固定腕部朝向的四自由度臂对偏角较大的笔先做桌面推扫，重拍后再抓，解除缺少独立腕转轴的限制。

## 源码运行时序图

固定仓库提交 d76d72012ab0a23df23ce472ab73e71589c4ab1e，按 `full_run.py` 静态核对（短模式直接进入相机串流）：

```mermaid
sequenceDiagram
  participant U as 操作者
  participant F as full_run.py
  participant C as camera_capture.py
  participant A as aruco_pose.py
  participant S as camera_stream.py
  U->>F: 进入完整模式
  F->>U: 可选调整 ArUco
  F->>C: 选择相机并留存标定照片
  C-->>F: 返回采集状态
  F->>A: 估计 ArUco 位姿，失败则退出
  F->>S: 启动相机流与机器人控制
```

## 工程实践

核对同一平面外参与夹爪允许角度，而不要把一次点动当作分拣试次。输出应分列检测、抓持保持、同色归箱或预设路由。

## 实验与评测

最终版表 1 共 196 次抓取试次，另有 130 次纠正扫动，不合并作试次。正确入箱 176/196；直接抓 92/98，先扫再抓 84/98。色域外三种物体以预设箱路由成功作为正确。

## 结论

**缺失 DoF 可用「检测朝向 + 环境交互扫动」部分补偿，而非一味堆硬件。**

1. **OBB 朝向** — 直接决定直抓 vs 纠偏分支。
2. **纠偏扫动** — 130/326 动作依赖此中间技能。
3. **极低成本** — ~200 USD 硬件栈可完成多色分拣。
4. **开源全栈** — 感知/标定/规划可复现。
5. **结构化前提** — 俯视固定相机与桌面布局是关键假设。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| 5-DoF+ 腕旋臂 | 硬件贵；本文用软件补偿 |
| 端到端 VLA | 本文经典 CV + 规则规划，可解释且轻量 |
| [FlatLab](./paper-flatlab.md) | 平面物体策略学习；本文笔具分拣工程实例 |

## 局限与风险

仅固定桌面和平面、七种笔及四类色箱；细笔滑脱、镜面反光和色调近邻使失败分布不均。正确入箱率不是开放类别的检测准确率。

## 关联页面

- [Manipulation](../tasks/manipulation.md)
- [VLA·预测·抓取 9 篇技术地图](../overview/vla-predict-grasp-9-papers-technology-map.md)

- [目标检测](../methods/object-detection.md)：对照相关方法与适用场景。

## 参考来源

- [4dof_pen_sorting_arxiv_2608_15968](../../sources/papers/4dof_pen_sorting_arxiv_2608_15968.md)
- [4dof-vision-robotic-pen-sorting](../../sources/repos/4dof-vision-robotic-pen-sorting.md)
- [具身智能小站 9 篇盘点（2026-08-24）](../../sources/blogs/wechat_embodied_station_9_papers_vla_predict_grasp_2026-08-24.md)

## 推荐继续阅读

- [arXiv:2608.15968](https://arxiv.org/abs/2608.15968)
- [4DoF_vision_robotic_pen_sorting](https://github.com/Anirudhpro/4DoF_vision_robotic_pen_sorting)
