---
type: entity
project_id: hmr-gpt
arxiv: "2612.23863"
project: https://nju3dv-humanoidgroup.github.io/HMR-GPT/
tags: [paper, nju, human-motion, hmr, motion-retargeting, monocular-video, agent]
status: complete
updated: 2026-12-28
summary: "HMR-GPT 用多模态 Agent 从单目视频中判断初始人体运动估计出错的部位及时间段，通过几何候选、留出帧验证和局部回滚改善世界轨迹及姿态。"
original:
  - ../../sources/papers/hmr-gpt-arxiv-2612-23863.md
sources:
  - ../../sources/papers/hmr-gpt-arxiv-2612-23863.md
related:
  - ./gvhmr.md
  - ./paper-tram-global-human-motion.md
  - ./paper-htd-refine-monocular-hmr.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/agent-planning-feedback.md
---

# HMR-GPT：单目人体运动的智能体精修

## 一句话定义

HMR-GPT 用多模态 Agent 从单目视频中判断初始人体运动估计出错的部位及时间段，通过几何候选、留出帧验证和局部回滚改善世界轨迹及姿态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HMR | Human Motion Recovery | 人体运动恢复 |
| IK | Inverse Kinematics | 局部运动学优化 |
| MPJPE | Mean Per-Joint Position Error | 平均关节位置误差 |
| RTE | Root Trajectory Error | 根轨迹误差 |
| PCHIP | Piecewise Cubic Hermite Interpolation | 分段保形插值 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 南京大学（NJU） |
| 作者 | Jiachen Zeng、Jingcheng Zheng、Linxin Zhang、Dinglong Fang、Xiao-Xiao Long |
| 论文版本 | [2612.23863v1](https://arxiv.org/abs/2612.23863v1) |

## 为什么重要

视频动作数据生产中，2D 重投影一致不代表全局轨迹或接触正确。HMR-GPT 在人体动作恢复、机器人重定向之前提供可审计的局部修复层，而非控制策略。

## 核心机制与流程

输入单目视频及 TRAM、GVHMR、GravHMR 等初始运动；统一成关节局部旋转、根方向与根平移，固定身体形状。GPT-6 Astra 根据源视频、SAM2/ViTPose、场景几何和相机可靠性编写/执行脚本。每个误差项 Pk 指定观测、约束、可编辑参数、独立时间段、锚点和保护组件。生成候选：身份重关联、PCHIP 锚点偏移与有界最小二乘、GeoCalib/COLMAP/ViPE、以中位数估计尺度、HTD-Refine、CCD IK。只改可信区间与自由度；用留出帧重投影、地标通过顺序和支撑关系检查；合成后重新积分全局轨迹，失败仅回滚冲突组件。最终统一三阶差分平滑，保护帧恢复原值。式(3) 对相邻根平移增量施加中点 heading 旋转并累加，保持步长和垂向位移；移动滑板支撑应在物体参考系检查，不能全程固定到地面。

```mermaid
flowchart LR
  N0["原视频 + 初始 HMR"] --> N1["Agent 诊断与局部计划 Pk"]
  N1["Agent 诊断与局部计划 Pk"] --> N2["几何候选求解"]
  N2["几何候选求解"] --> N3["留出帧和支撑验证"]
  N3["留出帧和支撑验证"] --> N4["局部合成 / 回滚"]
  N4["局部合成 / 回滚"] --> N5["统一平滑的 4D 动作"]
```

## 源码运行时序图

**不适用**：官方项目仓库只包含项目展示、论文、图像和演示视频，未核验可执行的精修实现。

## 实验与评测

25 个 EMDB-2 动相机序列、191 个 RICH 静相机视角（50 动作）、三初始估计器×两相机内参×两数据集共12组，各一次完整 pass；作者报告组内相对下降后算术平均：W-MPJPE100 −26.8%、RTE −32.1%、Jitter −67.0%。本次独立重算表1 W 指标 −26.7869%（EMDB −29.9563%，RICH −23.6175%），并验证式(3)的合成旋转保持步长；未复现评估。3DPW-PC 6 clips，GVHMR MPJPE −31.4–32.6%；3DPW-OC 23段 −11.5–12.0%。

## 与其他设置对比

按初始人体运动估计器与相机内参分组，对比精修前后的世界轨迹。接触和运动幅度还需单独验收。表A5 滑板 1704帧案例 W 1588.47→186.92mm、RTE 12.290→0.854%，FS 3.978→4.855mm/frame（地面计量不是板上滑移）。全局地面锁定可将该例32.82m路程压至0.71m，Agent 回滚。接触并非所有指标改善。

## 结论

定位为已有 HMR 的离线补救，而不是替代 HMR backbone。

- 保留原估计可验证的组件；分开根平移与朝向、局部姿态。
- 支撑面参考系和留出帧比盲目全局降残差更关键。
- 全局轨迹修复与脚滑指标分别验收。
- 先验证数据与接触再进入机器人重定向和物理可行性。

## 局限与风险

遮挡长、低视差引起的深度/尺度不可辨识；Agent 独立运行可能采取不同区间和候选；数字来自作者单次分组评估，未报告闭环机器人或完整运行时延。公开仓是项目展示素材，未见可运行精修、训练或部署代码/权重与许可证，不把 README 当作开源实现。

## 工程实践

复现前先固定原文、代码或展示版本、输入与评测口径；公开接口/离线指标不替代真实机器人任务验收。

## 关联页面

- [gvhmr](./gvhmr.md)
- [paper-tram-global-human-motion](./paper-tram-global-human-motion.md)
- [paper-htd-refine-monocular-hmr](./paper-htd-refine-monocular-hmr.md)
- [robot-motion-retargeting-workflow](../methods/robot-motion-retargeting-workflow.md)
- [agent-planning-feedback](../methods/agent-planning-feedback.md)

- [相关纵深路线](../../roadmap/depth-motion-retargeting.md)

## 参考来源

- [论文与官方资料核验](../../sources/papers/hmr-gpt-arxiv-2612-23863.md)
- [原文](https://arxiv.org/abs/2612.23863v1)
- [项目页](https://nju3dv-humanoidgroup.github.io/HMR-GPT/)

## 推荐继续阅读

- [原文与附录](https://arxiv.org/abs/2612.23863v1)
