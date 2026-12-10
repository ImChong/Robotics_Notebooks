---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-affordances-from-human-videos-as-a-versatile-representat
arxiv: "2304.08488"
venue: "CVPR 2023"
code: https://github.com/shikharbahl/vrb
project: https://robo-affordances.github.io/
original:
  - ../../sources/papers/aff-2304-08488-vrb_arxiv_2304_08488.md
  - ../../sources/repos/shikharbahl-vrb.md
summary: "VRB（CVPR 2023）：从第一视角人类视频中提取接触点 c 与后接触轨迹 τ，并映射回无人入镜的首帧消除人-机域差，支撑无奖励探索、离线采数、目标条件学习与动作空间搜索四类机器人范式。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_affordances-from-human-videos-as-a-versatile-representat.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
  - ../../sources/papers/aff-2304-08488-vrb_arxiv_2304_08488.md
  - ../../sources/repos/shikharbahl-vrb.md
---

# VRB

**Affordances from Human Videos as a Versatile Representation for Robotics**（CVPR 2023）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Affordances from Human Videos as a Versatile Representation for Robotics——在清单中归入 **Action（Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Affordance | Action possibility (Gibson) | 环境/物体对 agent 提供的可交互机会 |
| HOI | Human-Object Interaction | 人–物交互，常作 affordance 监督来源 |
| VLM | Vision-Language Model | 视觉–语言模型，用于 affordance 推理与接地 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 综述把 affordance 学习拆成感知、推理、引导动作三段（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），本条目是其中一段的代表文献之一。
- 可顺着 [技术地图](../overview/affordance-awesome-technology-map.md) 的同分组条目横向阅读同方向工作。

## 流程总览

```mermaid
flowchart TD
    subgraph EX["从人类第一视角视频提取标签"]
        V["视频 V = {I_1..I_T}"] --> HD["手-物检测模型：每帧手框 h_t 与接触变量 o_t"]
        HD --> TC["取首次接触时刻 t_contact"]
        TC --> CP["肤色分割：手周边与接触物体框相交的点 → 拟合 GMM 得接触点 c"]
        TC --> TJ["t_contact 之后的手框序列 → 后接触轨迹 τ"]
        TJ --> HG["单应矩阵补偿相机自运动，映射回起始坐标系"]
        CP --> HL["映射回人未入镜的首帧（消除人-机视觉域差）"]
        HG --> HL
    end
    HL --> TR["训练 affordance 模型 f_θ：ResNet 编码 + 反卷积出 K 个热图（空间 softmax）+ Transformer 预测轨迹；局部裁剪作输入"]
    TR --> AF["(c, τ) = f_θ(I_t)：接触点 + 后接触轨迹"]
    AF --> P1["离线数据收集 → k-NN / 行为克隆"]
    AF --> P2["无奖励探索：精英轨迹拟合分布 h 引导采样"]
    AF --> P3["目标条件学习：以到目标图像的距离排序轨迹"]
    AF --> P4["affordance 作为动作空间：GMM 得离散 (c, τ) 集合供搜索"]
```

图依据：论文 §3.1–3.3（Fig.2、Fig.3）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | CVPR 2023 |
| 方法名（清单标注） | VRB |
| 分组 1 | Action · Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action |
| 论文 | <https://arxiv.org/abs/2304.08488> |

## 核心机制（归纳）

VRB 将第一视角人类操作视频中首次接触时刻的皮肤分割接触点 $c$ 与后续手腕轨迹 $\tau$（经单应矩阵补偿相机自运动）映射回「无人手遮挡的起始帧」，训练 ResNet + 反卷积空间热图 + Transformer 轨迹预测网络 $f_\theta(I_t) \to (c, \tau)$，并用于离线数据采集、无奖励探索、目标条件策略与 GMM 动作搜索四种下游范式。

## 评测与指标

- **离线模仿学习数据采集（Table 1）**：在 8 个未见真实场景上用各模型先采数再训练 k-NN 与行为克隆，VRB 采集数据的策略成功率大幅领先仅预测接触点的 HAP、Hotspots 及 HOI / Random 基线。
- **冻结表征微调对比（Table 2）**：在三个 Franka 仿真环境上仅微调 2K 步（R3M 原论文需 20K 步），VRB 视觉表征在全部任务上超越 R3M，表明其学到了与交互强相关的结构化特征。

## 原文核对

通读 `arXiv:2304.08488v1` 正文 §1–§5、Algorithm 1 与 Table 1–4。[原文归档](../../sources/papers/aff-2304-08488-vrb_arxiv_2304_08488.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor User as demo.py CLI
  participant Net as VRBModel (TrajAffCVAE + ResNet)
  participant Inf as inference.py (run_inference)
  participant Seg as LangSAM 物体检测
  User->>Net: 加载权重并读入目标图像 (resize 1008x756)
  User->>Inf: run_inference(net, image_pil)
  Inf->>Seg: 对预设物体词表预测检测框 bboxes
  loop 每个物体裁剪框
    Inf->>Net: net.inference(inp_img) 输出接触热图 pc 与轨迹 ic
    Inf->>Inf: GaussianMixture 拟合采样接触点并叠加箭矢轨迹
  end
  Inf-->>User: 保存叠加可视化结果 kitchen_out.png
```

> 核对依据（2026-12-10）：[`shikharbahl/vrb@a3aaa272`](https://github.com/shikharbahl/vrb/tree/a3aaa272fddfa6c766d1a0069b486c6cece60f31) · [`demo.py`](https://github.com/shikharbahl/vrb/blob/a3aaa272fddfa6c766d1a0069b486c6cece60f31/demo.py)、[`inference.py`](https://github.com/shikharbahl/vrb/blob/a3aaa272fddfa6c766d1a0069b486c6cece60f31/inference.py)。

## 工程实践

- 公开仓 `shikharbahl/vrb` 覆盖预训练模型推理与可视化（`demo.py`）；实机部署时需将二维图像接触点与轨迹投影到 3D 深度点云并接入末端位姿/力控闭环。
- 面向不同下游任务可结合 Table 4 的数据量设置迭代收集（如门/抽屉/锅盖等场景按轮次 `Ns` 增量拟合探索分布）。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 与仅输出 2D 接触热图的 Hotspots / HAP 相比，VRB 同时预测后接触手部运动方向 $\tau$ 并通过首帧重投影消除了人手遮挡带来的视觉域差。

## 结论

**VRB 证明了「将人类视频中的接触点与后接触轨迹重投影回无手首帧」可同时作为高效的机器人交互先验、数据采集引导与迁移表征。**

- **人–机视觉域差可通过时间重投影低成本消解**：把 $t_{\text{contact}}$ 的信息投回无人手入镜帧，直接让训练表征适配机器人初始观测。
- **接触点 + 后接触方向比静态热图更接近可执行动作**：无须人工写死后接触运动原语即可支持开抽屉、提锅盖等铰接操作。
- **开源仓以推理入口为主**：公开脚本验证视觉 affordance 预测与叠加渲染，完整真机硬件与探索脚本需按各自平台接口对接。

## 局限与风险

1. 人类视频单应矩阵运动补偿假定场景近似静态刚体，相机剧烈旋转或动态背景可能引入轨迹投影漂移。
2. 公开仓 `inference.py` 的物体词表与参数偏向厨房/日常刚体交互，迁移到精细双臂或柔性物体需重新微调。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [`sources/papers/affordance_awesome_affordances-from-human-videos-as-a-versatile-representat.md`](../../sources/papers/affordance_awesome_affordances-from-human-videos-as-a-versatile-representat.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2304.08488>
- [arXiv PDF](https://arxiv.org/pdf/2304.08488)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1 可操作表示、3.2 从第一视角视频学习 affordance、3.3 四种机器人学习范式）、§4 实验设置开头

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2304.08488)
