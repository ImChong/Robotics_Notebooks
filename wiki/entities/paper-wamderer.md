---
type: entity
project_id: wamderer
arxiv: "2612.04359"
project: https://cvlab-kaist.github.io/WAMderer/
code: https://github.com/cvlab-kaist/WAMderer
status: complete
updated: 2026-12-04
tags: [paper, world-model, navigation, video-generation]
summary: "以与像素对齐的相机射线，在同一扩散模型中联合生成走行视频与相机轨迹。"
original:
  - ../../sources/papers/wamderer_arxiv_2612_04359.md
sources:
  - ../../sources/papers/wamderer_arxiv_2612_04359.md
related:
  - ../methods/generative-world-models.md
  - ../methods/visual-3d-reconstruction.md
---

# WAMderer：联合预测相机路径与沿途画面 | WAMderer: Spatially Grounded World-Action Model for Coherent Traversals

## 一句话定义

根据短历史、起始画面与目标图像，在一个模型中生成既能朝向目标又与沿途画面相符的相机运动。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VAE | Variational Autoencoder | 把 RGB 与射线图编码到潜空间 |
| DiT | Diffusion Transformer | 联合生成与去噪骨干 |
| RoPE | Rotary Positional Embedding | 给视觉和动作 token 共享时空坐标 |
| ATE | Absolute Trajectory Error | 以轨迹误差衡量运动相符程度 |

## 为什么重要

单独预测视频或路线可能得到看起来合理、实际却彼此矛盾的结果。WAMderer 把“从哪里看”和“会看到什么”放在同一个时空坐标系，从而能直接测二者是否一致。

## 核心机制与流程

相机运动用逐像素 Plücker 射线图表示，和视觉 token 共享三维 RoPE。辅助深度分支从共同特征预测几何；训练另约束朝目标的相对方向与距离，并用真值深度、位姿将可见区域的预测残差跨视角对齐。真值几何只用于训练，不是部署时输入。目标图可替换成同一位姿的不同天气外观，以降低靠外观捷径对齐的风险。

```mermaid
flowchart LR
    A["历史帧、起始帧和目标图"] --> B["共享时空坐标的联合 DiT"]
    D["训练时目标相对方向、深度与可见区域残差约束"] -.-> B
    B --> C["RGB 未来帧"]
    B --> E["射线图及相机轨迹"]
    C --> F["从视频估计运动"]
    F --> G["与生成轨迹比较"]
    E --> G
```

## 实验与评测

- CARLA 留出 120 序列，另在没有加入训练的 LookOut 第一视角实拍视频上验证跨域生成；协议使用 4 帧历史与起止条件，输出 77 帧、512×512、16 fps。
- 表 1 对联合生成基线 Aether，目标到达代理分数为 **0.708 / 0.567** 对 **0.592 / 0.375**（CARLA / LookOut）。CARLA 的插值路线后生成对照 VGGT-Ω + VGGT-Diff 为 **0.892**；WAMderer 的跨视角 MEt3R 亦非最低。报告的是生成指标而非真机成功率。
- LookOut 没有仿真真值位姿，运动比较依赖估计器；附录另用 CARLA 已知轨迹分析这种估计的误差。不能把生成视频恢复的轨迹当作真机里程计真值。

## 与其他工作对比

和先规划后渲染不同，这里联合生成路线与视频，不要求预设轨迹。和 [视觉三维重建](../methods/visual-3d-reconstruction.md) 不同，输出是条件化未来与相机运动，不是重建整个固定场景的可编辑几何。

## 工程实践

先对齐相机内参与坐标约定，再比较模型射线解出的路径和从合成视频重新估计的路径。把几何误差、目标图匹配和画面质量分开报告，并在有真值的 CARLA 设置下量化估计器误差；不要用预测窗外的任务外推。

### 源码运行时序图

**不适用**：官方仓库 `cvlab-kaist/WAMderer`（commit `e6080c8`）经核对仅含 README 与 Release Plan 静态资产（`code_file_count=0`），推理、训练与权重均处于待发布状态。

## 局限与风险

固定时长、靠近预测窗的视觉目标，不证明可长程自主导航；训练依赖有标注的深度和相机位姿。发布仓仅提供项目说明、静态资产及预计算演示入口，官方发布计划仍把推理代码、权重、交互演示、CARLA 数据与训练代码列为待发布，因此不画“已运行源码”时序。

## 结论

最有价值的验证是同时对照动作轨迹、从生成画面恢复的运动与目标条件，避免只用视频观感推断世界动作模型的空间一致性。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md)

## 参考来源

- [论文与仓库核对归档](../../sources/papers/wamderer_arxiv_2612_04359.md)
- [项目主页](https://cvlab-kaist.github.io/WAMderer/) · [发布计划](https://github.com/cvlab-kaist/WAMderer/tree/e6080c8088bbd4fcad4231133b7247508538e76c#-release-plan)

## 推荐继续阅读

- [论文附录：评测、数据与限制](https://arxiv.org/html/2612.04359v1)
