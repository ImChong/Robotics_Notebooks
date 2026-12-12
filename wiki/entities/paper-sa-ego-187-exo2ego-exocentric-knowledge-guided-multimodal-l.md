---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-12-12
arxiv: "2503.09143"
code: https://github.com/iLearn-Lab/AAAI26-Exo2Ego
project: https://egovisiongroup.github.io/Exo2Ego.github.io/
venue: "AAAI 2026"
summary: "Exo2Ego 学习同步第一与第三人称视频的表征映射，在仅有第一人称视频的推理中补充估计的第三人称特征，用于视频理解和问答。"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_noarxiv_187_exo2ego-exocentric-knowledge-guided-mult.md
sources:
  - ../../sources/papers/sun_awesome_ego_noarxiv_187_exo2ego-exocentric-knowledge-guided-mult.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Exo2Ego：用第三人称知识理解第一人称视频 / Exocentric Knowledge Guided MLLM for Egocentric Video Understanding

Haoyu Zhang、Qiaohui Chu、Meng Liu、Haoxiang Shi、Yaowei Wang、Liqiang Nie（哈尔滨工业大学深圳、鹏城实验室、山东建筑大学），AAAI 2026。

## 一句话定义

Exo2Ego 在训练中学习同步第一、第三人称片段的特征映射；推理只用第一人称视频，把该视频特征与映射得到的第三人称特征一并交给语言模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| MLLM | Multimodal Large Language Model | 输入视频和指令，生成理解结果 |
| CCL | Cycle Consistency Loss | 约束第一、第三人称特征往返映射 |
| KL | Kullback–Leibler Divergence | 对齐预测与实际第三人称特征分布 |
| LoRA | Low-Rank Adaptation | 第三阶段调整语言模型的低秩参数 |

## 为什么重要

第一人称视频难收集，观察角度又不同于大量现成外部机位视频。该方法用配对数据学习视角对应关系；与推理时检索或采集外部视频不同，它生成的是特征，不是第三人称画面。

## 核心机制

1. **配对数据：** Ego-ExoClip 从 Ego-Exo4D 的同步机位中按动作文字标注抽取时间窗，论文报告过滤后有 2,925 组视频、261.3K 条描述、约 1.1M 个 ego/exo/文本训练配对。配对数不是独立视频数。
2. **准备示范侧：** 从已初始化的视觉骨干出发，先在第三人称片段与相应文本上适配示范分支。
3. **同步映射：** 冻结语言模型与外部视角视觉编码器，调整第一人称编码器与双向映射。循环一致性约束往返表征可恢复，KL 约束预测外部特征分布；第一人称和外部特征不是像素一一对应。
4. **指令微调：** 主要用 EgoIT 第一人称视频—指令，保留原视角和估计外部视角的表示，并用 LoRA 调整 LLM。评测输出为答案或检索等视频理解结果，而非动作指令。

```mermaid
flowchart LR
  P["同步双视角片段 + 文本"] --> E["适配外部视角分支"]
  P --> M["学习双向表征映射：CCL + KL"]
  E --> M
  M --> F["使用 EgoIT 微调指令跟随"]
  X["推理时：仅第一人称视频"] --> F
  F --> O["视频理解或问答输出"]
```

## 评测与指标

| 项目 | VideoLLaMA2 | Exo2Ego | 口径 |
| --- | ---: | ---: | --- |
| EgoSchema | 51.7 | 61.3 | 表 2，准确率；同表 GPT-4o 为 72.2 |
| QAEgo4D 闭式问答 | 48.5 | 62.1 | 表 2，不是开放式问答分数 |
| Charades-Ego | 68.1 | 70.9 | 表 2，mAP |
| EgoPlan | 29.3 | 42.7 | 表 2，视频规划题的准确率，不是真机任务成功率 |

## 与其他工作对比

和未做专门 ego/exo 适配的 VideoLLaMA2 相比，同表多数任务结果更好，但不同模型的可用训练数据和适配预算并不统一；表 2 的 QAEgo4D 开放式分数、EgoSchema 不支持「全面超过所有模型」。读表 5 与表 9 可分别检查数据与分阶段消融，而不是把准确率差异全部归因于映射模块。

## 工程实践

- 固定仓库版本 `a3869c81d8a8faea0c897da5b717629df6cedc3e`，Apache-2.0。三个脚本要求不同 JSON 字段：Stage 1 外部视角，Stage 2 同步 ego/exo，Stage 3 第一人称指令。
- README 明示仓库不自带 Exo2Ego 检查点。还需准备基础语言/视觉模型、视频与阶段标注，代码许可不覆盖上游数据。论文在 16 张 A800 上评测，本次仅静态核对，不承诺开箱复现。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant S1 as stage1.sh
  participant S2 as stage2.sh
  participant S3 as stage3.sh
  participant T as videollama2/train.py
  S1->>T: stage1，读取外部视频与文本
  T-->>S2: 保存第一阶段检查点
  S2->>T: stage2，读第一阶段权重与同步成对视频
  T->>T: 按阶段冻结分支，训练特征映射
  T-->>S3: 保存第二阶段检查点
  S3->>T: stage3，第一人称指令数据与 LoRA
  T->>T: 训练并保存 LoRA 与非 LoRA 可训练参数
```

## 常见误区与局限

同步双视角只在方法训练中用于建立映射，不能把推理误画成两路相机输入。论文也说明第一人称训练与测评数据的规模、多样性仍有限。此处的跨视角迁移不是视角无关的动作重定向，更不是机器人执行验证。

## 结论

把外部机位的知识迁到第一人称表征后，模型可用单段第一人称输入回答更丰富的问题。要判断对新任务是否有用，先分开检查同步配对的质量、评测指标和可获得的数据。

## 关联页面

- [第一人称感知技术地图](../overview/sun-awesome-ego-technology-map.md) · [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)（187/249）。
- [模仿学习](../methods/imitation-learning.md) · [VLA](../methods/vla.md) · [操作任务](../tasks/manipulation.md) · [遥操作](../tasks/teleoperation.md)：视频理解只是数据与表征的上游环节。

## 参考来源

- [论文与代码核对记录](../../sources/papers/sun_awesome_ego_noarxiv_187_exo2ego-exocentric-knowledge-guided-mult.md)
- [会议论文](https://doi.org/10.1609/aaai.v40i15.38244) · [作者项目页](https://egovisiongroup.github.io/Exo2Ego.github.io/) · [官方源码](https://github.com/iLearn-Lab/AAAI26-Exo2Ego)

## 推荐继续阅读

- 对照论文图 3、图 4 与附录各阶段消融，区分合成配对方式、正式训练目标与固定评测口径。
