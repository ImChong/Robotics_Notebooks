---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2511.09141"
summary: "RGMP：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_rgmp-recurrent-geometric-prior-multimodal-policy.md
sources:
  - ../../sources/papers/humanoid_pnb_rgmp-recurrent-geometric-prior-multimodal-policy.md
related:
  - ../overview/paper-notebook-category-06-manipulation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# RGMP

**RGMP: Recurrent Geometric-prior Multimodal Policy for Generalizable Humanoid Robot Manipulation** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：06_Manipulation）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

RGMP 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置、原文入口和依据论文方法部分画出的「流程总览」，不给实验结论。

## 流程总览

```mermaid
flowchart TD
    A["人类语音指令 I + RGB 观测 O"] --> B["GSS 第一阶段：Qwen-VL 在图像中框出目标物体 Box"]
    B --> C["GSS 第二阶段：结合物体相对位置与 Yolov8n-seg 形状信息的几何常识 + 上下文 C"]
    C --> D["VLM 生成回复 P：语音应答 / 技能选择"]
    D -->|"P 含 Skill"| E["从技能库选取预训练技能模型"]
    E --> F["ARGN：Stem 提取 F0"]
    F --> G["Spatial Mixing Block：ADM 自适应衰减 W + RoPE + 递归 WKV"]
    G --> H["Channel Mixing Block 重分配通道权重"]
    H --> I["3 个 Stage 多尺度特征 F1/F2/F3 可学习加权融合"]
    I --> J["初始动作 a_in = Linear(C3x3(Ff))"]
    J --> K["与 GMM（K=6，EM 估计）各聚类中心比较 Mahalanobis 距离"]
    K --> L["取最近聚类中心 作为最终动作 a*"]
    M["120 条人类示教 d_i=(J,O)"] -.->|"MSE 训练 ARGN；EM 拟合 GMM Θ"| F
```

图依据：论文 §3 Methodology（§3.1 GSS、§3.2 ARGN 与 GMM）、Algorithm 1 / Fig.3；示教数据见 §4.2

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 06_Manipulation |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/06_Manipulation/rgmp-recurrent-geometric-prior-multimodal-policy` |
| arXiv | <https://arxiv.org/abs/2511.09141> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是 RGMP 的待读条目：标题给出了它的三个关键词——循环结构、几何先验、多模态策略——但本库尚未核验其中任何一条。**

- 已落地的信息仅为分类 06_Manipulation 与 arXiv 2511.09141；「实验与评测」明确留空，可泛化操作的主张目前只有标题层面的依据。
- 本页不能作为量化指标或消融结论的引用出处，需要数据时直接走 arXiv 原文。
- 当前用途只是检索入口：上溯 [06_Manipulation 分类页](../overview/paper-notebook-category-06-manipulation.md) 与 [总索引](../overview/humanoid-paper-notebooks-index.md)；深读笔记完成后补成完整摘要。

## 与其他工作对比

- 与 [paper-notebook-category-06-manipulation](../overview/paper-notebook-category-06-manipulation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-06-manipulation](../overview/paper-notebook-category-06-manipulation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [Manipulation](../tasks/manipulation.md)：RGMP 面向可泛化的人形机器人操作任务，结合多模态语义与几何先验输出操作动作。
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md)：RGMP 基于 120 条人类示教轨迹训练循环几何网络并拟合 GMM 以实现多模态操作模仿学习。

## 参考来源

- [humanoid_pnb_rgmp-recurrent-geometric-prior-multimodal-policy.md](../../sources/papers/humanoid_pnb_rgmp-recurrent-geometric-prior-multimodal-policy.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2511.09141>
- [arXiv PDF](https://arxiv.org/pdf/2511.09141)：已通读方法部分（实验与附录以略读为准）：§3 Methodology（3.1 GSS、3.2 ARGN）、§4.1–4.2 与 Algorithm 1

## 推荐继续阅读

- [机器人论文阅读笔记：RGMP](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/RGMP__Recurrent_Geometric-prior_Multimodal_Policy_for_Generalizable_Humanoid_Manipulation/RGMP__Recurrent_Geometric-prior_Multimodal_Policy_for_Generalizable_Humanoid_Manipulation.html)
- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
