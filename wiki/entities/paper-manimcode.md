---
type: entity
project_id: manimcode
project: https://liang-zhengyang.github.io/manimcode/
arxiv: "2611.08294"
tags: [paper, video-generation, multimodal, coding-agent]
status: complete
updated: 2026-12-16
summary: "训练同一个 4B 模型编写、看帧审阅并修改 Manim 程序，把渲染错误和画面缺陷纳入纠错循环。"
original: ../../sources/papers/manimcode-arxiv-2611-08294.md
sources:
  - ../../sources/papers/manimcode-arxiv-2611-08294.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/video-generation-workflow.md
  - ./manim.md
---

# ManimCode：学习教学动画的视觉自纠错 | ManimCode: Learning Visual Self-Correction for Educational Animation

## 一句话定义

同一个 4B 模型先写 Manim 动画程序，再根据渲染报错或画面批评改代码，并在预算内保留评分最高的可渲染版本。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| SFT | Supervised Fine-Tuning | 用带角色标记的写作、审阅和修改轨迹训练 |
| RL | Reinforcement Learning | 在模型自己产生的修改状态上训练修订器 |
| RS | Render Success | 成功渲染的比例，不等同于内容正确 |
| VQ | Video Quality | 只对渲染成功的样本计算的视频质量 |

## 为什么重要

能导出视频不代表讲清楚了：标题可能压住表格，公式可能写错，解释也可能缺步骤。只给模型最终代码，会丢掉「哪里坏了、怎样修、修完有没有更好」这些信号。

## 核心机制

ManimData 保存 24,034 条经渲染验证和质量过滤的场景记录，包括中间程序、运行错误、视觉反馈和修订。数据构建时用 27B 模型结合检索到的 API 资料生成与审阅。ManimCode 以 Qwen3.5-4B 为底座做角色条件 SFT，再让修订器针对自己的草稿与失败状态采样修改，通过渲染和无参考质量反馈做 RL。27B 教师参与构建与训练，不参与 4B 推理循环。

```mermaid
flowchart TD
    A["请求与检索到的 API 资料"] --> B["Writer 写初稿"]
    B --> C["Manim 渲染"]
    C -->|报错| D["Reviser 按执行错误修订"]
    C -->|成功| E["Reviewer 看采样帧并评分"]
    E --> F["更新最佳可渲染版本"]
    E -->|有缺陷且预算未尽| D
    D --> C
    F -->|停止或预算用尽| G["输出最佳版本而非最后一版"]
```

## 实验与评测

| 评测 | 相同推理循环下：底座 → ManimCode |
| --- | --- |
| ManimData-test（500 条） | 渲染成功率 52.6% → 96.6%，VQ 2.48 → 2.94 |
| ManimBench（100 条） | 渲染成功率 82.0% → 97.0%，VQ 3.00 → 3.44 |

长视频实验固定提纲与渲染预算，只替换场景生成模块：Code2Video 完成数 19/117 → 107/117，TheoremExplainAgent 53/239 → 239/239。完成数不是学生学习效果，也不是原系统采用最强模型时的对比。

## 与其他工作对比

同一循环只做轨迹 SFT 时，两套基准的渲染成功率已达 88.6% 和 92.0%；加入修订器 RL 再提高 8 和 5 个百分点。ManimBench 视频质量则从 3.45 到 3.44，不能把 RL 的收益描述为所有质量指标都提高。

## 工程实践

给渲染错误和内容问题用不同验收规则。例如先确认程序可执行，再检查标签有没有重叠、画面有没有截断、示例数值是否正确。保留可回退的最好版本，并保存修改前后帧与评分。将这套验收思路用到机器人论文动画时，应另查坐标系、单位和运动方向；动画正确不等于机器人控制有效。

## 局限

抽帧审阅可能漏掉短暂缺陷；评分和保留最好版本也不能保证数学或教学内容正确。作者项目页尚未公开完整实现、数据下载和可确认的检查点，流程图来自论文方法，不是运行源码时序。

## 结论

反馈闭环让模型学到如何修正程序而不只是生成程序。报告中 RL 的主要收益是更常成功渲染，不能替代对画面和内容的独立检查。

## 关联页面

- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)
- [视频生成流程](../methods/video-generation-workflow.md)
- [Manim](./manim.md)

## 参考来源

- [论文 v1](https://arxiv.org/html/2611.08294v1) · [官方项目页和示例](https://liang-zhengyang.github.io/manimcode/) · [一手资料核对笔记](../../sources/papers/manimcode-arxiv-2611-08294.md)

## 推荐继续阅读

先看[项目页的失败与修订示例](https://liang-zhengyang.github.io/manimcode/#examples)，再用原文表 2 区分推理循环、轨迹 SFT 和修订器 RL 的贡献。
