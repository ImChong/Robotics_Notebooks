---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "不对候选矩形逐个打分；生成密集的夹爪抓取图，利用最新腕部观测改动作。"
project_id: gg-cnn
arxiv: "1804.05172"
code: "https://github.com/dougsm/ggcnn"
original:
  - ../../sources/papers/shenlan-course-gg-cnn.md
sources:
  - ../../sources/papers/shenlan-course-gg-cnn.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/visual-servoing.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# GG-CNN：生成式平面抓取与闭环 / Closing the Loop for Robotic Grasping: A Real-time, Generative Grasp Synthesis Approach

## 一句话定义

不对候选矩形逐个打分；生成密集的夹爪抓取图，利用最新腕部观测改动作。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| GG-CNN | Generative Grasping Convolutional Neural Network | 回归密集抓取图 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["腕部深度"]
  N1["每像素质量、朝向、宽度"]
  N2["选优"]
  N3["视觉伺服反复更新"]
  N0 --> N1 --> N2 --> N3
```

## 源码运行时序图

按 [固定源码 0c50aa7](https://github.com/dougsm/ggcnn/tree/0c50aa7600e8a30d44c5c85cebd6e3394a81f30e) 静态核对 `eval_ggcnn.py；models/common.py`。此路径只评离线图片，不等于论文技术中的腕部 PBVS；周期不可套用。

```mermaid
sequenceDiagram
  participant I as 输入和入口
  participant M as 核心处理
  participant O as 结果与输出
  I->>M: Cornell/Jacquard 数据加载器读图像，默认深度开而 RGB 关
  M->>M: GGCNN.compute_loss 内调用 forward，预测质量、角度余弦正弦和宽度
  M-->>O: post_process_output 转回角度/宽度，可选计算矩形匹配、出图或导出
```

作者另一公开仓的 [ROS1/Kinova 闭环示例](https://github.com/dougsm/ggcnn_kinova_grasping/tree/61f8970f2a190e44c9732d6064cdc72c7a49adaf) 中，`run_ggcnn.py::depth_callback` 在深度回调中裁图、填洞、预测并发布抓取目标；`kinova_closed_loop_grasp.py::command_callback` 在伺服开启时根据当前位姿更新速度参考，再由独立的 100 Hz 循环发布。100 Hz 是代码中的命令发布配置，不是网络、相机或实测硬件频率。本次未运行。

## 工程实践

论文报告未见对抗形状物体集 83%、家用物体集 88%、动态杂乱条件 81%；各自是作者设定，不与 Cornell 图像准确率直接对比。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

动态移动条件下，对抗形状 66/80、家用物体 106/120；动态杂乱 76/94。6 ms 网络、19 ms 管线及约 50 Hz 能力与试验深度输入 30 Hz 区分；末端接近目标约 70 mm 后不再更新抓取目标。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

平面夹爪先验不覆盖任意空间进给角；深度阴影及夹爪碰撞仍需独立检查。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [visual-servoing](../methods/visual-servoing.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-gg-cnn.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
