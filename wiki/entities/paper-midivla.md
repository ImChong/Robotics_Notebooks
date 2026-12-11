---
type: entity
project_id: midivla
tags: [paper, vla, latent-action, internet-video, manipulation, hit, hitsz, ntu, tsinghua]
status: complete
updated: 2026-12-11
arxiv: "2612.16918"
project: https://weiyu0726.github.io/midivla/
code: https://github.com/Weiyu0726/MiDiVLA
summary: "对视频变化做多尺度残差量化，用最粗层的九个潜动作 token 预训练视觉语言动作模型。"
original: ../../sources/papers/midivla_arxiv_2612_16918.md
sources:
  - ../../sources/papers/midivla_arxiv_2612_16918.md
  - ../../sources/repos/midivla.md
related:
  - ../concepts/latent-action.md
  - ../methods/vla.md
  - ../methods/robot-learning-data-pipelines.md
---

# MiDiVLA：用视频的多尺度解耦潜动作预训练 VLA | MiDiVLA: Pretraining Vision-Language-Action Models with Multi-Scale Decoupled Latent Actions from Internet Videos

## 一句话定义

把视频帧之间的变化压成多尺度表示，用最粗层的九个离散 ID 作为潜动作伪标签，再以有动作标签的机器人轨迹适配控制头。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 从图像和指令预测动作 |
| IDM | Inverse Dynamics Model | 从帧对估计状态变化 |
| FDM | Forward Dynamics Model | 从初始观测和潜动作预测未来 |
| MSRQ | Multi-Scale Residual Quantization | 逐级量化前一尺度剩余的信息 |
| MSE | Mean Squared Error | 用于动作回归探针的均方误差 |

## 为什么重要

能重建视频不等于学到机器人需要的动作：背景、纹理和视角也能改善重建。MiDiVLA 试着把有用的动作信息集中在最粗一级，并单独检验哪一级适合下游策略。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 哈尔滨工业大学（威海、深圳）、南洋理工大学 S-Lab、山东大学、睿创微纳、清华大学 |

## 核心原理

逆动力学编码后，以共享码本残差量化为 3×3、4×4、5×5 三层。正常分支重建后帧；共享解码器的辅助分支扰动最粗层 S1、保留细层，并训练输出回到初始帧。时间组合分支联合两段变化预测两步后的画面。S1 前没有其他尺度可以绕过约束，但不能据此说细层完全没有动作信息。

## 流程总览

```mermaid
flowchart LR
    A["按时间采样视频帧"] --> B["逆动力学编码"]
    B --> C["粗到细残差量化"]
    C --> D["正常重建、退化约束与时间组合"]
    C --> E["九个 S1 潜动作标签"]
    E --> F["视觉语言动作预训练"]
    F --> G["机器人监督微调执行动作头"]
```

## 源码运行时序图

按[固定提交](../../sources/repos/midivla.md)核对；公开导出包含各尺度，策略配置再选 S1。

```mermaid
sequenceDiagram
    autonumber
    participant T as train_tokenizer.py
    participant A as LAQTrainer
    participant E as export_bridge.py
    participant J as 多尺度 JSONL
    participant P as policy/pretrain.sh
    participant D as JAX train 和 DatasetFactory
    T->>A: 构造 tokenizer 并训练
    A-->>T: 保存 tokenizer 检查点
    E->>E: 载入权重并按帧偏移配对
    E->>J: 写入 delta1 delta2 delta3
    P->>D: 启动 latent_pretraining.train 并选择 S1
    D->>J: 读取图像 token 指令和多尺度动作标签
    J-->>D: delta1 提供九个训练目标
```

## 工程实践

PyTorch 训练和导出量化器，JAX 训练策略。SSv2、EgoDex、BridgeData V2 与初始 LWM 参数须另取。SimplerEnv 接入依赖 LAPA evaluator、匹配的动作分箱和视觉 tokenizer。本次未训练或评测。

## 评测与结果

| 同用 EgoDex 预训练 | LAPA | UniVLA | MiDiVLA |
|---|---:|---:|---:|
| SimplerEnv 四项平均成功率（表 IV） | 52.1% | 57.3% | 64.6% |
| Franka 四项平均成功率（图 9） | 38.7% | 49.3% | 61.7% |

这是同类预训练条件下的**方法间对比**，不是同一方法加 EgoDex 前后。Franka 每项用 100 条成功轨迹微调，不是零样本。在 LARY 探针，MiDiVLA 平均 51.08%，机器人组合 55.45%，但人类组合 46.71% 低于 LAPA-DINOv3 的 64.19%。

## 局限与风险

潜动作不等同于末端或电机指令，控制能力仍依赖机器人示范和执行接口。训练、导出和样例可读；未核实论文检查点可下载，仓库未见整体许可证，不能以第三方 LAPA MIT 代替。

## 对比与选型

LAPA 与 UniVLA 也是潜动作预训练路线；MiDiVLA 额外干预不同量化尺度，保留粗一级作为监督。表 IV 对齐 EgoDex 后才比较策略，不将探针成绩替代机器人结果。

## 结论

SSv2 消融仅用 S1 为 60.4%，全尺度为 54.2%，S2 或 S3 各为 45.8%。更多重建信息并不一定带来更好的动作监督。

- 比较策略时对齐预训练数据与机器人微调轨迹数量。
- 不把 LARY 探针成绩当成闭环操作成功率。
- 复现前先核对 S1 标签数和动作分箱配置。

## 关联页面

- [潜动作](../concepts/latent-action.md) · [VLA](../methods/vla.md) · [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)

- [纵深路线](../../roadmap/depth-vla.md)

## 参考来源

- [论文](../../sources/papers/midivla_arxiv_2612_16918.md) · [源码](../../sources/repos/midivla.md)

## 推荐继续阅读

- [作者项目主页](https://weiyu0726.github.io/midivla/)
