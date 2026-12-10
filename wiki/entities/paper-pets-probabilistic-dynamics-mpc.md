---
type: entity
tags: [paper, world-models, survey-curated, embodied-wm-six-routes]
status: complete
updated: 2026-12-10
arxiv: "1805.12114"
summary: "PETS（具身世界模型六路线专题）：概率动力学集成+不确定性传播增强 CEM，真机样本高效 MBRL 代表。"
original: ../../sources/papers/pets-probabilistic-dynamics-mpc_arxiv_1805_12114.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
  - ../../sources/papers/pets-probabilistic-dynamics-mpc_arxiv_1805_12114.md
related:
  - ../overview/embodied-wm-six-routes-technology-map.md
  - ../overview/embodied-wm-route-planning.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
---

# PETS

**PETS** 收录于 [具身智能研究室 · 具身世界模型六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) **规划主导型** 段。本页为知识库 **策展编译** 详情节点；量化指标以原文 PDF / 项目页为准。

## 一句话定义

概率动力学集成+不确定性传播增强 CEM，真机样本高效 MBRL 代表。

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

## 流程总览

```mermaid
flowchart TD
    INIT["随机控制器跑 1 个 trial<br/>初始化数据集 D"] --> TRAIN["训练 PE 动力学模型<br/>B 个 bootstrap 概率网络 (各用有放回重采样的 D_b)"]
    TRAIN --> LOOP["每个时间步 t (MPC)"]
    LOOP --> SAMP["CEM 采样候选动作序列 a_t:t+T"]
    SAMP --> TS["Trajectory Sampling<br/>P 个粒子, 按 bootstrap 传播 s_{t+1} ~ f_θb(s,a)"]
    TS --> EVAL["对粒子轨迹累计奖励取平均<br/>评估动作序列"]
    EVAL --> UPD["更新 CEM 分布"]
    UPD -->|"迭代采样"| SAMP
    UPD --> EXEC["仅执行最优序列的第一个动作 a*_t"]
    EXEC --> REC["记录 (s_t, a*_t, s_{t+1}) 加入 D"]
    REC --> LOOP
    REC -->|"trial 结束"| TRAIN
```

图依据：论文 §4 Uncertainty-aware dynamics models（PE）/ §5 Planning and control（TS、CEM）/ §6 Algorithm 1

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项 | 内容 |
|----|------|
| **路线** | 规划主导型 |
| **出处** | [arXiv:1805.12114](https://arxiv.org/abs/1805.12114) |
| **文内角色** | 概率动力学集成+不确定性传播增强 CEM，真机样本高效 MBRL 代表。 |

## 结论

**PETS 在六路线框架下的读法：先看预测输出被谁消费，再看是否改善真实行动——而非只看网络新旧或画面观感。**

- 归入 **规划主导型** 的判断标准是 **闭环职责**，不是模型架构标签。
- 与同路线邻接工作对照时，优先比较 **动作条件性、物理一致性与部署接口**。
- 细节数字与开源状态以原文为准；本页服务图谱导航与交叉引用。

## 实验与评测

- **本页无量化数字**：六路线综述只给出该工作在 taxonomy 中的定位，未转述实验表格；成功率、消融与实机协议以 [arXiv:1805.12114](https://arxiv.org/abs/1805.12114) 为准。
- **该路线该看的指标**：任务成功率、规划时延与 rollout 步数、模型误差随预测时域的放大速度。
- **综述的评价取向**：按文内判断「评价从画质转向行动效用」，读实验时先问预测是否改善了真实执行，再看画面观感（见 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)）。

## 与其他工作对比

- **同路线邻接工作**（综述 **规划主导型** 段）：[Visual Foresight](./paper-visual-foresight-latent-mpc.md)、[PlaNet](./paper-planet-latent-dynamics.md)、[TD-MPC2](./paper-td-mpc2.md)。
- **对照要点**：PETS 用 **概率集成显式建模模型不确定性**，把不确定性直接写进 MPC 目标；视觉/隐空间路线则先解决「从高维观测里学出可规划的状态」。
- **跨路线区分**：规划主导型的闭环职责是「执行时预测后果、由外部规划或验证裁决动作」；与其他路线的分界是 **预测结果被谁消费**，不是模型架构或参数量。定量对照回到各自原文，本页不做跨论文数字拼接。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [规划主导型 分类 hub](../overview/embodied-wm-route-planning.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)

- [模型预测控制](../methods/model-predictive-control.md)：用于理解滚动时域决策。

## 参考来源

- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)
- [arXiv PDF](https://arxiv.org/pdf/1805.12114)：已通读方法部分（实验与附录以略读为准）：§3 MBRL 框架、§4 不确定性感知动力学模型、§5 规划与控制（含 5.1–5.2）、§6 算法摘要；§7 实验与附录略读
- [pets-probabilistic-dynamics-mpc_arxiv_1805_12114](../../sources/papers/pets-probabilistic-dynamics-mpc_arxiv_1805_12114.md)

## 推荐继续阅读

- [arXiv:1805.12114](https://arxiv.org/abs/1805.12114)

- 核对（2026-11-02）：原 arXiv 编号 1805.08034 对应的是另一篇论文，已按 arXiv 官方记录（API 标题、作者、提交日期）更正为 1805.12114。
