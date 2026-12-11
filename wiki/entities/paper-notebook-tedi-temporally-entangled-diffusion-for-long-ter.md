---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2307.15042"
summary: "去噪扩散概率模型（DDPM）逐步、小增量地合成样本——这种渐进性是其关键。TEDi 把这种渐进性应用到运动序列，并扩展 DDPM 以实现随时间变化的去噪，从而把\"扩散时间轴\"与\"运动时间轴\"两条轴纠缠（entangle）起来。具体：维护一个运动缓冲区（motion buffer），里面是越靠后越噪的姿态序列，对其迭代去噪，自回归地生成任意长的帧序列。每个扩散步只推进运动时间轴、而扩散时间轴保持静止，于是干净帧从缓冲区滑出、末端追加新噪声向量，实现长时程动作合成，适用于角色动画等。"
original: ../../sources/papers/humanoid_pnb_tedi.md
sources:
  - ../../sources/papers/humanoid_pnb_tedi.md
related:
  - ../overview/paper-notebook-category-14-human-motion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# TEDi

**TEDi: Temporally-Entangled Diffusion for Long-Term Motion Synthesis** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：14_Human_Motion），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

去噪扩散概率模型（DDPM）逐步、小增量地合成样本——这种渐进性是其关键。TEDi 把这种渐进性应用到运动序列，并扩展 DDPM 以实现随时间变化的去噪，从而把"扩散时间轴"与"运动时间轴"两条轴纠缠（entangle）起来。具体：维护一个运动缓冲区（motion buffer），里面是越靠后越噪的姿态序列，对其迭代去噪，自回归地生成任意长的帧序列。每个扩散步只推进运动时间轴、而扩散时间轴保持静止，于是干净帧从缓冲区滑出、末端追加新噪声向量，实现长时程动作合成，适用于角色动画等。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| TEDi | Temporally-Entangled Diffusion |
| DDPM | 去噪扩散概率模型 |
| Motion Buffer | 运动缓冲区（越后越噪） |
| Temporal Axis | 运动时间轴 |
| Diffusion Time-axis | 扩散时间轴 |
| Auto-regressive | 自回归生成 |

## 为什么重要

- **"滑动缓冲 + 时间轴去噪"是长时程生成的优雅机制**，对人形长时程动作/规划有借鉴；
- **自回归续写**契合在线控制（边生成边执行），与 UniAct 的流式思路相通；
- 把"扩散步"与"时间步"解耦/纠缠是值得迁移的生成范式；
- 长时程稳定性是人形长任务的共性挑战。

## 流程总览

```mermaid
flowchart TD
    subgraph TR["训练"]
        A["从数据集取 K 帧运动序列<br/>表示：根 xz 位移 + 根高度 + 6D 关节旋转 + 脚接触标签"] --> B["按时变噪声调度逐帧加噪<br/>随机调度与单调递增调度按固定概率混合"]
        B --> C["1D U-Net（时间轴 1D 卷积 + 1D attention）<br/>直接预测干净运动序列"]
        C --> D["损失：扩散损失 + FK 位置损失 + 脚接触损失"]
    end
    subgraph INF["推理：运动缓冲区递归生成"]
        E["初始化缓冲区：一段运动按递增噪声加噪<br/>首帧噪声最低、末帧最高"] --> F["步骤 1：模型并行去噪整个缓冲区"]
        F --> G["步骤 2：缓冲区首帧已干净，弹出并写入输出帧"]
        G --> H["步骤 3：在缓冲区末尾追加新高斯噪声帧"]
        H --> F
    end
    TR -->|"训练好的模型 Mθ"| INF
```

图依据：论文 §3.1–3.4、Fig. 2 / Fig. 3。

## 核心机制

1. **时间纠缠扩散 TEDi**：把渐进去噪搬到运动时间轴；
2. **运动缓冲区 + 滑动生成**：干净帧滑出、末端续噪；
3. **任意长自回归合成**：长时程稳定；
4. **角色动画应用**：长时程动作合成。

方法拆解（深读笔记小节）：两轴纠缠：运动时间轴 × 扩散时间轴；运动缓冲区 + 滑动生成；应用；🧭 整体流程（mermaid）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

扩散做**长时程**动作合成难： - 一次性生成超长序列**代价高、不稳**； - 朴素自回归易**断裂/漂移**。

TEDi 要：把扩散的渐进性"搬到"运动时间轴，**滑动缓冲**式地生成任意长动作。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 14_Human_Motion |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/14_Human_Motion/TEDi__Temporally-Entangled_Diffusion_for_Long-Term_Motion_Synthesis/TEDi__Temporally-Entangled_Diffusion_for_Long-Term_Motion_Synthesis.html> |
| arXiv | <https://arxiv.org/abs/2307.15042> |
| 作者 | Zihan Zhang、Richard Liu、Kfir Aberman、Rana Hanocka（芝加哥大学 / Google） |
| 发表 | 2023 年 7 月 |
| 笔记阅读日期 | 2026-06-21 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**TEDi 的真正动作是把「扩散步」重新分配到运动时间轴上：用一个越靠后越噪的滑动缓冲区换取任意长度的自回归生成，而不是把序列一次性生成完。**

- 起作用的机制是 **运动缓冲区 + 随时间变化的去噪**：每个扩散步只推进运动时间轴、扩散时间轴保持静止，干净帧从缓冲区滑出、末端续接新噪声，从而同时绕开「一次性生成超长序列代价高且不稳」与「朴素自回归易断裂/漂移」两个坑。
- 适用边界是**生成范式而非控制器**：本页定位在角色动画式的长时程动作合成，对人形长时程动作/规划是可借鉴的结构，但不等于可直接部署的全身控制。
- 边生成边执行的自回归特性契合在线控制（本页指其与 UniAct 的流式思路相通），这是它对具身任务最有迁移价值的一面。
- 本页为深读笔记编译的笔记摘要，未给出量化 benchmark 与消融；长时程稳定性到底能撑多久，须回到笔记页与论文 PDF 核对。

## 与其他工作对比

- 与 [paper-notebook-category-14-human-motion](../overview/paper-notebook-category-14-human-motion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Diffusion-based Motion Generation (基于扩散模型的运动生成)](../methods/diffusion-motion-generation.md) — 按运动位置分配噪声的滑动缓冲区别于整段同步去噪，应检查窗口边界与长时序连贯性。
- [DeepMimic: 示例引导的技能学习](../methods/deepmimic.md) — 持续生成的动画若用于物理执行，还需独立跟踪器，动作长度可扩展不等于长期控制稳定。

- 分类父节点：[paper-notebook-category-14-human-motion](../overview/paper-notebook-category-14-human-motion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_tedi.md](../../sources/papers/humanoid_pnb_tedi.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/14_Human_Motion/TEDi__Temporally-Entangled_Diffusion_for_Long-Term_Motion_Synthesis/TEDi__Temporally-Entangled_Diffusion_for_Long-Term_Motion_Synthesis.html>
- 论文：<https://arxiv.org/abs/2307.15042>
- [arXiv PDF](https://arxiv.org/pdf/2307.15042)：已通读方法部分（实验与附录以略读为准）：§3.1 运动表示、§3.2–3.3 时间纠缠扩散与训练（损失函数）、§3.4 推理
- 核对（2026-11-02）：对照 arXiv:2307.15042 摘要与 §3.3、§3.4、结论；「每个扩散步只推进运动时间轴、扩散时间轴保持静止」即摘要原话（stationary diffusion time-axis，结论称 stationary motion buffer），与 §3.3 的 T=K（两轴等同）及每步并行去噪整个缓冲区并不矛盾，未改正文。

## 推荐继续阅读

- [机器人论文阅读笔记：TEDi](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/14_Human_Motion/TEDi__Temporally-Entangled_Diffusion_for_Long-Term_Motion_Synthesis/TEDi__Temporally-Entangled_Diffusion_for_Long-Term_Motion_Synthesis.html)
