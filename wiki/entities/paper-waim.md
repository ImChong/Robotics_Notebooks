---
type: entity
status: complete
project_id: paper-waim
updated: 2026-12-18
arxiv: 2612.26898
venue: arXiv
tags: [paper, robotics, manipulation]
summary: "把末端位姿和夹爪状态渲染成动作图像序列，与未来 RGB 一起建模。共享视觉表征由按本体区分的轻量解码器转成数值动作。"
sources:
  - ../../sources/papers/paper-waim.md
original:
  - ../../sources/papers/paper-waim.md
related:
  - ../methods/diffusion-policy.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
---

# WAIM：跨本体的世界动作图像模型 | Scaling Cross-Embodiment Manipulation with World Action Image Models

## 一句话定义

把末端位姿和夹爪状态渲染成动作图像序列，与未来 RGB 一起建模。共享视觉表征由按本体区分的轻量解码器转成数值动作。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| WAM | 世界动作模型 | 预测未来图像与动作表征 |

## 为什么重要

跨机器人动作编码不一致，可先对齐空间运动表示，再让各控制头解释成自身命令。

## 核心机制与方法

```mermaid
flowchart LR
    A["多本体录像及动作标签"] --> B["统一动作图像与未来画面建模"]
    B --> C["本体专用解码器输出动作"]
```

## 工程实践与评测

团队：国防科技大学、武汉大学、北京人形机器人创新中心、北京大学、深圳大学和中科院等。约 7,000 小时跨本体示范，一套模型评测 LIBERO、LIBERO-Plus、RoboTwin 2.0 和 RoboColiseum；三项 Franka 与智元 G2 真机任务平均比各自训练的 π0.5 高 10.84 个百分点。

## 局限与对比边界

图像表示共享不等于数值动作接口通用；真实对比限于论文的机体和任务，不能推导任意新机体无需适配。


## 关联

- [相关方法](../methods/diffusion-policy.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/paper-waim.md)

## 结论与继续阅读

优先在原文对照方法图、主结果表和对应实验条件。 本条未验证可运行实现。
