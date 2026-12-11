---
type: entity
project_id: stereovit
arxiv: "2612.07985"
project: https://kristen-z.github.io/projects/stereovit/
code: https://github.com/cvg/stereovit
title: "StereoViT: Stereo Vision Transformer for Robust Robot Manipulation｜面向鲁棒机器人操作的双目视觉 Transformer"
tags: [paper, stereo-matching, depth-estimation, manipulation, diffusion-policy]
status: complete
updated: 2026-12-11
original:
  - ../../sources/papers/stereovit.md
  - ../../sources/repos/stereovit.md
related:
  - ../methods/stereo-matching-foundation-models.md
  - ../methods/diffusion-policy.md
  - ../tasks/bimanual-manipulation.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/stereovit.md
  - ../../sources/repos/stereovit.md
summary: "StereoViT 在单次前向中把校正双目图转为视差，同时提供可冻结用于 Diffusion Policy 的立体中间特征；论文分别验证视差、仿真策略和未见场景真机操作。"
---

# StereoViT: Stereo Vision Transformer for Robust Robot Manipulation｜面向鲁棒机器人操作的双目视觉 Transformer

## 一句话定义

StereoViT 用共享 ViT 编码左右图，再用跨视角注意力得到立体表示，一路回归左视图视差，另一路在论文中把冻结的中间层接给操作策略。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| ViT | Vision Transformer | 两个视图复用的编码器 |
| EPE | End-Point Error | 视差预测的像素误差 |
| OOD | Out-of-Distribution | 与示教场景分布不同 |

## 为什么重要

[立体匹配基础模型](../methods/stereo-matching-foundation-models.md)不只能输出深度。它的中间特征也可以供 [Diffusion Policy](../methods/diffusion-policy.md) 读取，减少为每项[操作任务](../tasks/manipulation.md)从头学双目融合的需求。

## 核心机制

共享编码器用 Depth Anything V2 初始化；左右 token 经交替的窗口、行和全局注意力建立对应。离散视差分桶搭配上采样恢复像素视差，不依赖推理时反复更新的视差轨迹。论文的策略分支取冻结的中间层，经轻量适配器后训练动作预测；不是把仓库的视差可视化脚本直接接成控制器。

```mermaid
flowchart LR
  L["左图"] --> E["共享单目编码器"]
  R["右图"] --> E
  E --> D["跨视角解码器"]
  D --> P["视差头与上采样"]
  P --> Z["结合标定换算深度"]
  D --> F["冻结特征 + 策略适配器"]
  F --> A["Diffusion Policy 动作"]
```

## 工程实践

- 同步校正双目后用仓库推理入口；像素视差转度量深度需要焦距、相机基线及适用的主点差，不能把任何未经校正的图片对直接解释成度量深度。
- 官方模型卡列三款权重：M 和 L 是合成训练的通用检查点，L-bench 是现实立体基准微调版。代码/权重许可为 CC BY-NC 4.0；未下载权重或运行 GPU。
- 下图据 [固定源码](https://github.com/cvg/stereovit/tree/29ce87e43586cb123fb9a26b0cd35007b3919455) 的 CPU/GPU 通用推理接口，展示视差路径；机器人策略训练部分未确认有配套发布。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant App as demo.py 或 API 调用
  participant Inf as stereovit.inference
  participant Net as StereoViT.forward
  participant Blocks as 编码器 / 解码器 / 视差头
  App->>Inf: 加载配置与 safetensors
  App->>Inf: 输入校正双目图
  Inf->>Net: 归一化并缩放至目标形状
  Net->>Blocks: 共享编码和跨视角解码
  Blocks-->>Net: 左视图视差和分布参数
  Net-->>Inf: 去除填充
  Inf-->>App: 恢复输入尺寸并缩放像素视差
```

## 实验与评测

论文将立体测试、DREDS 抓取和控制策略分开。微调后的 L 使用同一权重参加五项视差基准测试，不能与只用合成训练的零样本设置混称。[双臂操作](../tasks/bimanual-manipulation.md)的 RoboTwin 2.0 比较仅覆盖六项：Hard 下 M 35.7%，重实现 StereoPolicy 20.8%，每方法每设置 600 回合。真机 Franka 的六项未见场景平均完整成功率为 57.5%，FoundationStereo 34.2%；每任务 20 个共享起点，不等于抓起率 84.2% 或跨机器人泛化。

## 与其他工作对比

对比组包含单目/双目 RGB、真值深度或点云、其他预训练特征。StereoViT-M 在上述 Hard 条件下较强，但 Easy 下多个冻结特征或 StereoPolicy 已接近。

## 结论

本研究支持双目骨干的价值不止于预测视差；冻结表示对指定视角和流程的下游操作有实测收益。

## 局限与风险

仿真只有六类任务，真机只用固定俯视双目与同款机械臂；未见桌布和物体不等于对随动相机、不同手臂和场景照明均有效。立体网络的吞吐不能当成机器人闭环响应时延。

## 关联页面

- [立体匹配基础模型](../methods/stereo-matching-foundation-models.md) · [Diffusion Policy](../methods/diffusion-policy.md) · [双臂操作](../tasks/bimanual-manipulation.md)

## 参考来源

- [论文、项目页与评测协议](../../sources/papers/stereovit.md)
- [官方仓库固定提交与发布边界](../../sources/repos/stereovit.md)

## 推荐继续阅读

- [论文表 4/5 与补充材料](https://arxiv.org/html/2612.07985v1) · [官方模型卡](https://huggingface.co/Kristen-Z/StereoViT)
