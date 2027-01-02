---

type: entity
tags: [paper, vln, vln-survey, navigation, embodied-ai, anu]
status: complete
updated: 2027-01-02
arxiv: "2307.15644"
summary: "从 HM3D/Gibson 1200+ 场景自动构建导航图、用 Co-Mod GAN 修复渲染图像、采样轨迹并用 EnvDrop Speaker 生成指令（依据 arXiv:2307.15644 §3.2，无风格迁移步骤），构建 490 万指令-轨迹对预训练数据。"
related:
  - ../overview/vln-10-papers-technology-map.md
  - ../overview/vln-category-02-algorithm-frameworks.md
  - ../tasks/vision-language-navigation.md
sources:
  - ../../sources/papers/vln_survey_08_scalevln.md
  - ../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md
  - ../../sources/papers/vln_10_papers_catalog.md
original: ../../sources/papers/vln_survey_08_scalevln.md
authors:
  - "Zun Wang"
  - "Jialu Li"
  - "Yicong Hong"
  - "Yi Wang"
  - "Qi Wu"
  - "Mohit Bansal"
  - "Stephen Gould"
  - "Hao Tan"
  - "Yu Qiao"
---

# ScaleVLN

**ScaleVLN** 收录于 [深蓝具身智能 · VLN 10 项代表性研究](https://mp.weixin.qq.com/s/2_dYaN6IeWn_vvS_jmGqRQ) **第 08/10** 篇，归类为 **02 算法框架**。

> 署名核对（2027-01-02）：[arXiv:2307.15644v2 作者元数据](https://arxiv.org/abs/2307.15644v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

从 HM3D/Gibson 1200+ 场景自动构建导航图、用 Co-Mod GAN 修复渲染图像、采样轨迹并用 EnvDrop Speaker 生成指令（依据 arXiv:2307.15644 §3.2，无风格迁移步骤），构建 490 万指令-轨迹对预训练数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLN | Vision-and-Language Navigation | 依据自然语言指令在环境中导航的具身任务 |
| R2R | Room-to-Room | Matterport3D 上经典逐步导航指令数据集 |
| VLM | Vision-Language Model | 视觉-语言多模态大模型，NaVid 等路线的骨干 |

## 为什么重要

- 证明数据规模扩展可显著抬升 R2R 等 benchmark 上限（R2R test 单次运行 SR：表 9 中 DUET 69% → DUET*+ScaleVLN 80%，后者另用 EnvEdit 图像增广与 CLIP ViT-H/14；摘要称相对此前 SoTA +11 个百分点，依据 arXiv:2307.15644 摘要与表 9）。
- 从 HM3D/Gibson 1200+ 场景自动构建导航图、用 Co-Mod GAN 修复渲染图像、采样轨迹并用 EnvDrop Speaker 生成指令（依据 arXiv:2307.15644 §3.2，无风格迁移步骤），构建 490 万指令-轨迹对预训练数据。

## 流程总览

```mermaid
flowchart TD
    A["HM3D（800 训练场景）+ Gibson（491 训练/验证场景）<br/>共 1200+ 无标注 3D 扫描"] --> B["构建导航图<br/>Habitat 采样视点 → 凝聚聚类合并 → 随机连边 → 图精修"]
    A --> C["修复有缺陷的渲染图像<br/>Co-Mod GAN（在 Matterport3D 渲染-相机图像对上训练）"]
    B --> D["轨迹采样<br/>参照 PREVALENT：两点间含 3-5 个中间节点的所有最短路径"]
    C --> D
    D --> E["指令生成<br/>EnvDrop Speaker（基于 LSTM，在 R2R 上训练）"]
    E --> F["ScaleVLN 数据集<br/>约 4.9M 指令-轨迹对"]
    F --> G["预训练 + 微调"]
    G --> H["下游任务：R2R / CVDN / REVERIE / R2R-CE"]
```

图依据：论文 §3.1–3.2、Fig. 2；预训练/微调的具体训练配方在 §4.3 之后，本图未展开。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 08/10 |
| 分组 | 02 算法框架 |
| 出处 | ICCV 2023 · arXiv:2307.15644 |
| 机构 | 澳大利亚国立大学、上海 AI Lab |

## 核心原理（归纳）

### 1）策展导读要点

**任务形式：** 从 HM3D/Gibson 1200+ 场景自动构建导航图、用 Co-Mod GAN 修复渲染图像、采样轨迹并用 EnvDrop Speaker 生成指令（依据 arXiv:2307.15644 §3.2，无风格迁移步骤），构建 490 万指令-轨迹对预训练数据。

### 2）策展导读要点

**机构/出处：** 澳大利亚国立大学、上海 AI Lab · ICCV 2023

### 3）策展导读要点

**在 VLN 地图中的位置：** 02 算法框架（#08/10）。

## 结论

**ScaleVLN 给出的是 VLN 的数据规模答案：与其改模型，不如把 HM3D/Gibson 的 1200+ 场景自动变成 490 万条指令-轨迹对，R2R test 单次 SR 因此从 DUET 的 69% 抬到 80%（80% 的配置另含 EnvEdit 与 CLIP ViT-H/14，见表 9）。**

- 真正起作用的是 **全自动数据管线**（导航图构建 → Co-Mod GAN 修复渲染图像 → 轨迹采样 → EnvDrop Speaker 指令生成，依据 §3.2），它把「场景多」转化成「可用监督多」；规模本身不自动等于收益，管线质量才是前提。
- 收益口径必须绑定设定：抬升发生在 **R2R 等离散图 benchmark** 上，而 benchmark 提升不等于真机部署，连续环境（VLN-CE）与离散图设定不可直接混比。
- 本页为清单索引（ICCV 2023，澳大利亚国立大学 + 上海 AI Lab，归入 **02 算法框架**）：**完整指标与消融以原文 PDF / 项目页为准**。

## 工程实践

- 从 HM3D / Gibson（1,200+ 场景）自动构建导航图并结合 Co-Mod GAN 修复渲染图像与 EnvDrop Speaker 生成 490 万预训练样本；随后在目标 benchmark 上微调。

### 源码运行时序图

对应官方仓库 [`wz0919/ScaleVLN@3bdff0d`](https://github.com/wz0919/ScaleVLN/tree/3bdff0d)（包含大规模预训练与微调代码 `VLN-DUET-RVR/map_nav_src/reverie/main_nav_obj_hm3d.py`、`agent_obj.py`、`env_hm3d.py`）。以下按 HM3D 规模化预训练/微调运行链展示：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "VLN-DUET-RVR/.../main_nav_obj_hm3d.py"
    participant Env as "env_hm3d.py (HM3DReverieObjectNavBatch)"
    participant DB as "ImageFeaturesDB2 & ObjectFeatureDB"
    participant Agent as "agent_obj.py (GMapObjectNavAgent)"
    participant Eval as "eval_utils.py"

    CLI->>DB: 加载大规模 HM3D 视角特征、物体特征与标注路径
    CLI->>Env: 构建连续/离散混合导航环境批处理实例
    loop 导航与目标定位
        Env-->>Agent: 返回当前视点全景及候选物体边界框
        Agent->>Agent: 更新拓扑 GraphMap 并由 VLNBert 预测下一步视点或停靠物体
    end
    CLI->>Eval: 汇总 SPL、SR 与 RGS 等指标
```

## 局限与风险：常见误区

1. VLN benchmark 提升不等于真机部署；连续环境 (VLN-CE) 与离散图设定不可直接混比。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

| 对比维度 | ScaleVLN（本文，ICCV 2023） | [DUET #07](./paper-vln-07-duet.md)（架构基线） | [HAMT #06](./paper-vln-06-hamt.md) | [SceneVerse++](./sceneverse-pp.md) |
|---|---|---|---|---|
| **核心杠杆** | **全自动数据规模扩展**：从 HM3D/Gibson 1,200+ 场景生成 **490 万**指令–轨迹对（Co-Mod GAN 修复 + EnvDrop Speaker） | 提出双尺度拓扑图模型架构（未做百万级自动数据扩增） | 层次化历史全景 ViT 架构 | 互联网视频自动扩展 R2R 风格数据 |
| **R2R 定量对比** | 单次执行 R2R test SR **80%**（含 EnvEdit 与 CLIP ViT-H/14，表 9） | R2R test SR **69%** | 早期历史全景 Transformer 基线 | 面向互联网视频规模化数据来源 |
| **设定边界** | 增益验证在离散导航图 benchmark 上，不直接等同连续环境或真机部署 | 离散导航图拓扑规划 | 离散导航图 | 跨源数据迁移 |

## 关联页面

- 技术地图：[vln-10-papers-technology-map.md](../overview/vln-10-papers-technology-map.md)
- 分类 hub：[vln-category-02-algorithm-frameworks.md](../overview/vln-category-02-algorithm-frameworks.md)
- 任务页：[vision-language-navigation.md](../tasks/vision-language-navigation.md)
- 原始 source：[vln_survey_08_scalevln.md](../../sources/papers/vln_survey_08_scalevln.md)

## 参考来源

- [vln_survey_08_scalevln.md](../../sources/papers/vln_survey_08_scalevln.md) — VLN 10 篇策展摘录
- [vln_10_papers_catalog.md](../../sources/papers/vln_10_papers_catalog.md)
- [wechat_shenlan_vln_10_papers_survey.md](../../sources/blogs/wechat_shenlan_vln_10_papers_survey.md)
- 论文：<https://arxiv.org/abs/2307.15644>
- [arXiv PDF](https://arxiv.org/pdf/2307.15644)：已通读方法部分（实验与附录以略读为准）：§3.1 VLN 训练资源、§3.2 增广数据生成（环境、导航图、图像修复、轨迹采样、指令生成）；§4 实验仅略读
- 核对（2026-11-02）：对照 arXiv:2307.15644 摘要、§3.2、表 9；管线去掉「风格迁移」改为论文的四步；R2R 69%→80% 经核为 test 单次 SR（DUET→DUET*+ScaleVLN），补注配置。

## 推荐继续阅读

- [VLN 10 篇技术地图](../overview/vln-10-papers-technology-map.md)
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md)
