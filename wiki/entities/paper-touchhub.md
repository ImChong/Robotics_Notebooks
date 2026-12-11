---
type: entity
project_id: touchhub
arxiv: "2612.07347"
project: https://touchhub2027.github.io/
title: "TouchHub｜从人类手套到灵巧手的触觉重定向"
summary: "TouchHub 把人类手套的触觉转换为目标机器人手原生触觉通道，通过共用 MANO 几何、修复接触轮廓和校准读数尺度，支持不重新训练映射器而接入新传感器。"
tags: [paper, tactile, dexterity, retargeting, manipulation]
status: complete
updated: 2026-12-08
original:
  - ../../sources/papers/touchhub.md
sources:
  - ../../sources/papers/touchhub.md
related:
  - ../methods/diffusion-policy.md
  - ../tasks/manipulation.md
  - ./paper-tacinf.md
  - ./touchscale.md
---

# TouchHub: Tactile Retargeting from Human Gloves to Dexterous Hands without Retraining｜从人类手套到灵巧手的触觉重定向

## 一句话定义

TouchHub 把手套记录的接触位置和响应映射到机器人手自己的触觉阵列；它转换的是训练用触觉，不是运动轨迹，更不是从 RGB 估计绝对接触力。

## 英文缩写速查

| 缩写 | 英文 | 含义 |
|---|---|---|
| MANO | Model with Articulated and Non-rigid defOrmations | 手部网格与表面坐标 |
| taxel | tactile element | 触觉阵列的采样单元 |
| FA | False Activation | 无真实接触区域出现的错误激活 |
| IK | Inverse Kinematics | 从动作目标求关节配置 |

## 为什么重要

关节位置能重定向，并不意味着戴手套采集的触觉可以直接交给机器人。压阻、光学、电容传感器既有不同读数尺度，也有不同覆盖。对[机器人操作](../tasks/manipulation.md)，关键是让人类示范使用与部署一致的原生触觉输入，而非给每种硬件另建表示。

## 核心机制

- 将两端的触觉采样位置配准到同一 MANO 表面，并仅在共享覆盖区运送强度与空间分布；对源未覆盖部位不合成接触。
- 几何传输会产生边缘扩散。局部网络用同一传感器的往返重建自监督学习恢复接触轮廓；单调响应标定用无标签触摸窗口对齐读数，而非拟合牛顿单位的绝对力。
- 接入新器件需要三维布局和无标签触摸，不需要相同接触在两个器件上的成对采样，不更新映射器参数。转换好的样本与真机示范共同训练[扩散策略](../methods/diffusion-policy.md)。

```mermaid
flowchart LR
  A["手套触觉与三维布局"] --> M["共同手表面：共享覆盖区"]
  B["目标触觉布局与无标签触摸"] --> M
  M --> R["修复接触轮廓"]
  B --> S["单调响应校准"]
  R --> T["目标原生触觉通道"]
  S --> T
  T --> P["与机器人示范联合训练策略"]
```

## 实验与评测

- **闭环操作（表 3）**：XHand 1 Pro 与 Sharpa W01 各测纸杯拆叠、擦白板、旋装灯泡；完整预算下六组平均 93.3%，区域编码对照 62.3%。这不是逐项击败全部对照，例如 Sharpa 的擦白板任务中 Robot only 是 100%，TouchHub 97%。
- **机制消融（表 4）**：12 个传输方向、3 个种子，几何传输与完整方案的虚假激活为 0.534 与 0.076，读取误差 1.54 与 0.60；10 mm 定位准确率没有同步上升（0.743 对 0.731）。

## 与其他工作对比

与固定阈值和分区编码相比，TouchHub 保留目标传感器的细颗粒空间读数；论文使用同一批人类示范进行对照，而不是用不同数量的人类数据解释差异。

## 工程实践

对新手套先检查布局、遮罩和原生通道维度，逐类测试未覆盖区域与空闲基线，然后再把转换后的触觉混入示范。附录 D 的策略按手型和任务分别训练，转换发生在训练前，不在部署控制回路增加转换器；这不等于省去策略推理。论文中的 30 Hz（XHand）和 15 Hz（Sharpa）是不同平台的闭环运行设置。

### 源码运行时序图

**不适用**：已核对 arXiv:2612.07347 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 结论

传感器几何与响应尺度分开处理后，异构手套数据能进入既有的机器人触觉编码接口；这与跨机器人部署一个统一策略是不同问题。

## 局限与风险

静止姿态配准不覆盖深度屈曲时手套滑动与手指曲率差；强度标定随抓握载荷分布变化，不提供绝对牛顿力，也不是三轴剪切力重定向。官方页面提供视频和交互展示，本次未见官方实现或权重，未运行训练或真机。

## 关联页面

- [TacInf](./paper-tacinf.md)：机器人触觉基础设施。
- [TouchScale](./touchscale.md)：论文引用的外部手套资料，不等同 TouchHub 的开放训练集。

## 参考来源

- [TouchHub 作者预印本及出处核对](../../sources/papers/touchhub.md)

## 继续阅读

- [TouchHub 项目演示](https://touchhub2027.github.io/) · [扩散策略](../methods/diffusion-policy.md)
