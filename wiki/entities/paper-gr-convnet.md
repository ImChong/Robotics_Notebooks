---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "生成式残差骨干直接回归抓取图；用两倍角的正余弦表达夹爪 180° 等价。"
project_id: gr-convnet
arxiv: "1909.04810"
code: "https://github.com/skumra/robotic-grasping"
original:
  - ../../sources/papers/shenlan-course-gr-convnet.md
sources:
  - ../../sources/papers/shenlan-course-gr-convnet.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# GR-ConvNet：生成式残差抓取预测 / Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network

## 一句话定义

生成式残差骨干直接回归抓取图；用两倍角的正余弦表达夹爪 180° 等价。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| GR-ConvNet | Generative Residual Convolutional Neural Network | 带残差骨干的生成式抓取网络 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["RGB-D"]
  N1["残差编码解码"]
  N2["密集质量、角度和宽度"]
  N3["选抓与执行"]
  N0 --> N1 --> N2 --> N3
```

## 源码运行时序图

按 [固定源码 183c6f6](https://github.com/skumra/robotic-grasping/tree/183c6f68c44c1c7ff0f07707e2db6fcfd6840d2d) 静态核对 `run_grasp_generator.py；GraspGenerator.run/generate`。available 文件只表明产出候选，不确认机械臂到达、碰撞检查或抓取成功。

```mermaid
sequenceDiagram
  participant I as 输入和入口
  participant M as 核心处理
  participant O as 结果与输出
  I->>M: 轮询请求文件，camera.get_image_bundle 读对齐 RGB-D
  M->>M: CameraData.get_data 预处理；model.predict 与 post_process_output 生成抓取图
  M-->>O: detect_grasps 取首个候选，以深度反投影和相机外参转到机器人系并保存 xyz+yaw
```

## 工程实践

Cornell/Jacquard 的图像矩形命中和真实抓取成功率分开；论文亦报告不同物体组的机器人实验。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

支持 n 通道输入，RGB-D 只是配置之一。Cornell 按图像分割 97.7%，按物体划分 96.6%；Jacquard 94.6%。矩形命中要求 IoU 大于 0.25、角差小于 30°；Baxter 家用集 334/350，对抗集 93/100，不和图像命中混报。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

图像分数并不保证三维可达或接触稳定；课程指定项目不是仓库官方实验的同义词。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-gr-convnet.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
