---
type: entity
project_id: aerialwam
title: "AerialWAM: Reconstructive Aerial World Action Model for Open-world Semantic-level Object-goal Search"
arxiv: "2612.42894"
tags: [paper, world-action-model, vision-language-navigation, object-goal-navigation, tsinghua]
institutions: [tsinghua]
authors: ["Tongtong Feng", "Binwei Zhang", "Jingyan Shi", "Xin Wang", "Wenwu Zhu"]
status: draft
updated: 2027-01-02
summary: "清华 AerialWAM 将语义描述生成的对象图像反复作为视觉条件，结合双专家世界动作模型做开放世界对象搜索。UAV-ON seen/unseen 成功率 34.62%/27.37%；仅初步室内真机展示，详细附录缺失。"
original:
  - ../../sources/papers/aerialwam_arxiv_2612_42894.md
sources:
  - ../../sources/papers/aerialwam_arxiv_2612_42894.md
related:
  - ./paper-worldvln-aerial-vln-wam.md
  - ./paper-rcl-2607-14997-aeroact-action-centered-world-action-models-for.md
  - ../tasks/vision-language-navigation.md
  - ../tasks/zero-shot-object-navigation.md
---

# AerialWAM｜开放世界语义对象搜索

[原始论文](https://arxiv.org/abs/2612.42894v1)

## 一句话定义

用当前观测和文本描述生成对象参考图像，让图像成为双专家世界动作模型的条件；每次新观测刷新参考图像，目标是提升探索与主动停止的可靠性，区别于按明确语言路线导航。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 联合预测与动作建模 |
| OGS | Object-Goal Search | 对象目标搜索 |
| OSR | Oracle Success Rate | 回合内曾进入目标区域的比例 |
| SR | Success Rate | 合格主动终止的成功率 |
| FSR | Failure-to-success Ratio | (OSR−SR)/SR，作者定义，不是误停概率 |

## 为什么重要

只提供语义目标而不提供目标坐标和参考图时，搜索与终止判断都需要依赖不完整证据。生成的参考图像既可补足任务描述，也可能产生并不存在的视觉细节，因此不能充当独立物理验收证据。

## 核心机制

论文 §3 描述三阶段训练：先监督对象图像重建（标注裁剪只用于训练），再冻结重建器训练 WAM（成功回报和未来视觉特征预测），最后联合训练两模块并保持输入编码器冻结。双 Transformer 专家分别理解与动作建模，在注意力中交换信息；环境反馈不参与反向传播，仅通过策略梯度估计。

```mermaid
flowchart TD
    A["语义目标与当前观测"] --> B["语义对象图像重建器"]
    B --> C["生成的参考图像"]
    A --> D["世界动作模型"]
    C --> D
    D --> E["理解与动作专家"]
    E --> F["任务决策"]
    F --> G["新的观测及独立成功判定"]
    G --> A
```

这里的重建是条件生成的目标图像，不等于对完整 3D 环境做几何重建，也不能把它当作真实目标的标签。图为论文概念流程，不是源码运行时序。

## 源码运行时序图

不适用：未找到公开的作者算法实现、权重及训练或推理入口；公开 arXiv 源包仅含论文 LaTeX。

## 工程实践

以统一基准的成功、曾达标、终止及路径效率分别比较。原论文中 UAV-ON 与 AerialDojo-200K 的判定半径和回合预算不等；不要直接横向把两个成功率当同难度指标。模型的目标参考图需与真实观测及独立验收区分。未给完整推理时延或硬件规格，不能称为已验证实时部署。

## 实验与评测

| 基准/场景 | AerialWAM SR | AeroAct SR | 差值 |
|---|---:|---:|---:|
| UAV-ON seen | 34.62% | 25.25% | +9.37pp |
| UAV-ON unseen | 27.37% | 18.97% | +8.40pp |
| AerialDojo-200K seen | 28.02% | 19.77% | +8.25pp |
| AerialDojo-200K unseen | 37.85% | 33.56% | +4.29pp |

三次实验均值，均为作者仿真报告。AerialDojo-200K 295 seen / 443 unseen 任务；unseen 类别中 6/12 未见。消融中未加重建、冻结重建器、联合训练的 unseen SR 分别 1.13%、10.38%、37.85%，冻结重建器时平均末端距离反而增加到 41.81 m。联合训练将其降为16.82 m；unseen FSR 0.16 仍高于 AeroAct 0.09。

## 对比

[WorldVLN](./paper-worldvln-aerial-vln-wam.md) 针对有明确路线指令的视觉语言导航；本工作采用语义对象描述，不等价任务。与 AeroAct 的作者对照提供了开放搜索基准，但尚非独立复现。

## 结论

生成式目标参考与观测闭环可作为任务理解的辅助条件；成功率仍偏低，真实环境可靠停止没有被统计证明。

- 分开报告曾到达与最终合格完成。
- 保证训练真值与部署观测隔离。
- 单独核对生成参考的错误与实际验收。
- 真实安全与时延需要独立实验，不能由仿真得分外推。

## 局限与风险

正文及源包可读；原论文反复引用、但未提供的 Appendix 影响基线与训练细节复核，故保留草稿。仅室内找鹰图片的初步物理演示，无真机成功率、重复数或长期稳定性数据。未见源码/模型公开。生成图像可能有幻觉，不能当真值。

## 关联页面

- [WorldVLN](./paper-worldvln-aerial-vln-wam.md)
- [AeroAct](./paper-rcl-2607-14997-aeroact-action-centered-world-action-models-for.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)
- [零样本对象导航](../tasks/zero-shot-object-navigation.md)
- [导航纵深](../../roadmap/depth-navigation.md)

## 推荐继续阅读

- [AerialDojo-200K 原始基准](https://arxiv.org/abs/2609.36066)

## 参考来源

- [原始论文归档](../../sources/papers/aerialwam_arxiv_2612_42894.md)
