---
type: entity
tags: [paper, sustech, samsung]
status: complete
updated: 2026-12-07
arxiv: "2612.00289"
venue: arXiv
project_id: proxy2policy
original:
  - ../../sources/papers/proxy2policy_arxiv_2612_00289.md
sources:
  - ../../sources/papers/proxy2policy_arxiv_2612_00289.md
summary: "从一张 RGB-D 图像建立够用的可交互三维代理，用它产生验证过的动作，再用沿这些动作渲染的几何条件生成腕视角训练视频。"
---

# Proxy2Policy：用单张图像的代理场景合成机器人示范 / From a Single Image to Robot Policies via a Proxy Scene

## 一句话定义

从一张 RGB-D 图像建立够用的可交互三维代理，用它产生验证过的动作，再用沿这些动作渲染的几何条件生成腕视角训练视频。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RGB-D | Red, Green, Blue and Depth | 主实验用的单帧颜色与深度输入 |
| VLM | Vision-Language Model | 解析技能和检查代理场景 |
| VLA | Vision-Language-Action | 用合成图像、动作后训练的策略 |
| LPIPS | Learned Perceptual Image Patch Similarity | 比较生成图像与真值的感知误差 |

## 为什么重要

单个拍摄视角看不到抽屉内部和遮挡支撑面。用同一份几何同时追求对接触准确、对外观逼真，会让两个目标相互牵制。代理场景只要求较可靠的操作几何；外观由另一路视频合成处理，因此能分别验收。

| 项目 | 内容 |
| --- | --- |
| 机构 | 南方科技大学、Samsung Robotics eXperience（三星机器人研究团队） |
| 论文 | From a Single Image to Robot Policies via a Proxy Scene |

## 核心机制

视觉语言模型分解物体中心技能并核对任务区域，深度反投影、SAM 3D 和 FoundationPose 用于尺度/配准；建模及审核智能体补挡住的支撑和关节，仿真试运行反馈给建模。已成功试验提取的物体中心技能在新布局转移，由 cuRobo 衔接并做物理检查。随后用 Meridian 以粗代理渲染作为相机/几何条件、参考图作为外观条件生成腕视角背景，将渲染的机器人和操作物体前景再合成；真机训练数据另用遮罩融合步骤。

## 流程总览

```mermaid
flowchart LR
  M0["单张 RGB-D 和任务说明"]
  M1["补任务相关几何并仿真验证"]
  M2["复用物体中心技能并规划动作"]
  M3["沿动作渲染代理条件并生成腕视角视频"]
  M4["对齐图像和动作后训练策略"]
  M0 --> M1 --> M2 --> M3 --> M4
```

## 工程实践

按阶段分别验收代理可接触面、开环回放、腕视角姿态对齐及真机执行。不要用视觉好看替代物理核验；保持同一轨迹与机器人前景，才能解释观测生成消融。公开 Meridian 是上游依赖，不是本论文端到端仓库。

| 项目 | 核查结果 |
| --- | --- |
| 源码运行时序图 | **不适用**：未核实可运行的官方项目源码。上述流程是论文方法，不代表复现通过。 |

## 评测与对比

四项仿真任务平均开环回放 99.0%，单视图基线最高 64.5%；固定动作及前景只换腕视角背景时，仿真闭环 π0.5 为 78.5%，GR00T N1.7 为 69.5%（比相应最好基线 +37.0/+46.5 个百分点）。AgileX Piper 四项实物任务每项 20 回合，由单帧为每项合成 100 条示范，平均得分 73.8% 对最佳基线 42.5%；抽屉任务放胶带但未关抽屉为 0.5 分，不能换算成 59 次完整成功。

## 结论

从一张 RGB-D 图像建立够用的可交互三维代理，用它产生验证过的动作，再用沿这些动作渲染的几何条件生成腕视角训练视频。

- 几何与外观分开生产和验收，不要求单视图完整重建房间。
- 报告开环动作回放与闭环策略得分各自的分母和条件。
- 复现真机表先固定半分规则，再比较训练数据和观测可迁移性。

## 局限与风险

主结果针对指定刚体/机构及标定设置；透明、可变形物体仍待验证。单 RGB 和移动操作是附录扩展案例，不能等同主表真机定量。未确认项目独立代码、策略或完整数据发布；公开上游模型并非项目发行。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：理解单帧几何能支持什么、遮挡区为何需要补全。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：对照可交互代理、相机观测和控制轨迹的不同验收。

## 参考来源

- [原文及通读记录](../../sources/papers/proxy2policy_arxiv_2612_00289.md)

## 推荐继续阅读

- [Meridian 上游模型](https://huggingface.co/Viggle/Meridian)
