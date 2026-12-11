---
type: entity
tags: [paper, world-models, survey-curated, embodied-wm-six-routes]
status: complete
updated: 2026-12-10
venue: "Science 314(5802):1118-1121, 2006"
summary: "Resilient Machines (Self-Modeling)（具身世界模型六路线专题）：从动作—感觉关系推断自身结构，损伤后搜索替代行为；身体也是世界的一部分。"
original: ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
related:
  - ../overview/embodied-wm-six-routes-technology-map.md
  - ../overview/embodied-wm-route-planning.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
---

# Resilient Machines (Self-Modeling)

**Resilient Machines (Self-Modeling)** 收录于 [具身智能研究室 · 具身世界模型六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) **规划主导型** 段。本页为知识库 **策展编译** 详情节点；量化指标以原文 PDF / 项目页为准。

## 一句话定义

从动作—感觉关系推断自身结构，损伤后搜索替代行为；身体也是世界的一部分。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 根据状态与动作预测未来观测/状态 |
| WAM | World Action Model | 联合未来与动作生成的具身策略 |
| MPC | Model Predictive Control | 滚动时域优化选动作 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 属于六路线 taxonomy 的 **规划主导型**：预测结果被用于 **执行时在模型中试走，外部规划/验证裁决动作。**
- 与 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md) 中同段工作对照阅读，避免与 WAM/评估/记忆类节点混淆。

## 核心机制

Resilient Machines (Self-Modeling)（具身世界模型六路线专题）：从动作—感觉关系推断自身结构，损伤后搜索替代行为；身体也是世界的一部分。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项 | 内容 |
|----|------|
| **路线** | 规划主导型 |
| **出处** | Bongard, Zykov, Lipson, [Science 314(5802):1118-1121, 2006](https://doi.org/10.1126/science.1133687)（无 arXiv 版） |
| **文内角色** | 从动作—感觉关系推断自身结构，损伤后搜索替代行为；身体也是世界的一部分。 |

### 方法流程图

```mermaid
flowchart LR
    A["执行动作并采集本体感觉反馈"] --> B["从动作-感觉关系推断自身结构 (自模型)"]
    B --> C["损伤或结构变化检测与自模型更新"]
    C --> D["在更新后的自模型中搜索替代行为"]
    D -->|"输出替代控制策略"| A
```

## 结论

**Resilient Machines (Self-Modeling) 在六路线框架下的读法：先看预测输出被谁消费，再看是否改善真实行动——而非只看网络新旧或画面观感。**

- 归入 **规划主导型** 的判断标准是 **闭环职责**，不是模型架构标签。
- 与同路线邻接工作对照时，优先比较 **动作条件性、物理一致性与部署接口**。
- 细节数字与开源状态以原文为准；本页服务图谱导航与交叉引用。

## 实验与评测

- **本页无量化数字**：六路线综述只给出该工作在 taxonomy 中的定位，未转述实验表格；成功率、消融与实机协议以 [Science 314(5802), 2006](https://doi.org/10.1126/science.1133687) 为准。
- **该路线该看的指标**：任务成功率、规划时延与 rollout 步数、模型误差随预测时域的放大速度。
- **综述的评价取向**：按文内判断「评价从画质转向行动效用」，读实验时先问预测是否改善了真实执行，再看画面观感（见 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)）。

## 与其他工作对比

- **同路线邻接工作**（综述 **规划主导型** 段）：[PETS](./paper-pets-probabilistic-dynamics-mpc.md)、[MuZero](./paper-muzero-planning-latent-dynamics.md)。
- **对照要点**：本文的预测对象是 **机器人自身的形态与动力学**（损伤后重建自模型再规划），而同路线多数工作预测的是 **环境如何响应动作**——自模型与环境模型的失效方式不同。
- **跨路线区分**：规划主导型的闭环职责是「执行时预测后果、由外部规划或验证裁决动作」；与其他路线的分界是 **预测结果被谁消费**，不是模型架构或参数量。定量对照回到各自原文，本页不做跨论文数字拼接。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [规划主导型 分类 hub](../overview/embodied-wm-route-planning.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)
- [Locomotion](../tasks/locomotion.md)：对照四足平台在结构损伤后通过自模型更新搜索替代步态的运动控制任务。

## 参考来源

- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)
- 核对（2026-11-02）：原编号 1903.00572 对应《Stable Operation of AlGaN/GaN HEMTs at 400°C in air for 25 hours》，本页论文（Bongard, Zykov, Lipson《Resilient machines through continuous self-modeling》，Science 2006）无 arXiv 版，已去掉 arxiv 字段、改引期刊 DOI（依据：arXiv API 标题/作者/提交日期 2019-03-01 与本页不符；Science 314(5802):1118–1121，DOI 经搜索结果得到，science.org 返回 403 未能直连核验）

## 推荐继续阅读

- [Science 314(5802), 2006](https://doi.org/10.1126/science.1133687)
