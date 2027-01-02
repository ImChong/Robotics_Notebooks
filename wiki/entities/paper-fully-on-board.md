---
type: entity
project_id: fully-on-board
tags: [paper, robot-learning, csiro]
status: complete
updated: 2027-01-02
arxiv: "2612.12066"
original:
  - ../../sources/papers/fully-on-board.md
sources:
  - ../../sources/papers/fully-on-board.md
related:
  - ../tasks/vision-language-navigation.md
  - ../tasks/locomotion.md
summary: "把 GemNav 的多模态路点和停止决策改为单次前向读出，经分组件强类型 TensorRT 导出部署到 Jetson，并用闭环测试排除视觉失效。"
authors:
  - "Peter Böhm"
  - "Saimunur Rahman"
  - "Abdelwahed Khamis"
  - "Sagun Man Singh Shrestha"
  - "Chris McCool"
  - "Peyman Moghadam"
---

# 嵌入式硬件上的全板载实时多模态 VLA 导航 / Fully On-Board: Real-Time Multimodal VLA Navigation on Embedded Hardware

> 署名核对（2027-01-02）：[arXiv:2612.12066v1 作者元数据](https://arxiv.org/abs/2612.12066v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

把 GemNav 的多模态路点和停止决策改为单次前向读出，经分组件强类型 TensorRT 导出部署到 Jetson，并用闭环测试排除视觉失效。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 从多模态目标及当前观测生成导航动作 |
| TRT | TensorRT | 板载部署推理引擎 |
| ADE | Average Displacement Error | 对应路点序列的平均位置偏差 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 澳大利亚联邦科学与工业研究组织机器人团队 |
| 作者或维护者 | Peter Böhm、Saimunur Rahman、Abdelwahed Khamis、Sagun Man Singh Shrestha、Chris McCool、Peyman Moghadam |

## 核心原理

GemNav 将路点与停止判断读为离散动作符号；单次前向方案并行读取对应位置的分布，再软解码为连续路点。导出时分组件配置精度，给敏感视觉算子保留 FP32 计算；缓存历史和目标视觉特征，每个 tick 只编码当前一帧，但历史仍增加 prefill 长度。

```mermaid
flowchart LR
  N0["编码新相机帧与缓存目标特征"] --> N1
  N1["单次前向读取路点和停止 logits"] --> N2
  N2["软解码路点后交导航控制"] --> N3
  N3["Spot 或 ANYmal 闭环并回测视觉敏感度"]
```

## 源码运行时序图

**不适用。** 未核实本论文的导出与板载部署代码；论文关联的 GemNav 工作 [arXiv:2607.06882](https://arxiv.org/abs/2607.06882) 不是本次导出包。未运行 TensorRT 或真机。

## 工程实践

未核实本论文的导出与板载部署代码；论文关联的 GemNav 工作 [arXiv:2607.06882](https://arxiv.org/abs/2607.06882) 不是本次导出包。未运行 TensorRT 或真机。

## 评测

§VI 中暖机基准 Thor 261 ms、Orin 398 ms；日志真机图像回放为 295/448 ms，冷启动首 tick 含加载为 1,011/2,161 ms。Spot 在约 41 米离线场地两种设备各 3/3，ANYmal 合计 5/6；样本很小，不能外推为安全保证。

## 对比与消融

图 9 的 962 ms 是 Thor 上自回归工作点；图注说明 AR 行使用 AR 训练检查点（单次读出检查点没有 AR 路径）。不要把图 9 称为只切换同一权重的解码器。表 III 中 15 个留出样本对 PyTorch 参考的 ADE 约 0.007–0.008 m。INT4 将进程峰值内存降约 30%，但实验延迟增 42–138%，仅图像目标模式失败；不能用 pose 目标的低终点误差替代视觉导航验证。

## 局限与风险

低路点误差不能验证图像仍对动作有影响，需配合视觉遮蔽和避障路径验证；261 毫秒量级的推理数据不包含所有现场的端到端响应成本。

## 结论

把 **Spot 或 ANYmal 闭环并回测视觉敏感度** 作为单独验证步骤。

- 对照原文或项目固定条件复现 **编码新相机帧与缓存目标特征**。
- 报告 **软解码路点后交导航控制** 时保留本页给出的数据与环境边界。
- 区分论文或维护者报告与本次静态核对，不将后者写成运行复现。

## 关联页面

- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md)
- [Locomotion](../tasks/locomotion.md)

## 参考来源

- [fully-on-board · papers](../../sources/papers/fully-on-board.md)

## 推荐继续阅读

- [Fully On-Board: Real-Time Multimodal VLA Navigation on Embedded Hardware](https://arxiv.org/abs/2612.12066v1)
