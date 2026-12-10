---
type: entity
tags: [paper, world-models, survey-curated, embodied-wm-six-routes]
status: complete
updated: 2026-12-10
arxiv: "2009.11193"
related:
  - ../overview/embodied-wm-six-routes-technology-map.md
  - ../overview/embodied-wm-route-model-building.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
sources:
  - ../../sources/papers/contactnets_arxiv_2009_11193.md
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
summary: "ContactNets（具身世界模型六路线专题）：结构化状态空间学习接触几何与物理约束的动力学；以预测精度与穿透检验为终点。"
original: ../../sources/papers/contactnets_arxiv_2009_11193.md
---

# ContactNets

**ContactNets** 收录于 [具身智能研究室 · 具身世界模型六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) **模型构建型** 段。本页为知识库 **策展编译** 详情节点；量化指标以原文 PDF / 项目页为准。

## 一句话定义

结构化状态空间学习接触几何与物理约束的动力学；以预测精度与穿透检验为终点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 根据状态与动作预测未来观测/状态 |
| WAM | World Action Model | 联合未来与动作生成的具身策略 |
| MPC | Model Predictive Control | 滚动时域优化选动作 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 属于六路线 taxonomy 的 **模型构建型**：预测结果被用于 **学习并验证世界预测器本身；输出侧重预测精度、物理一致性与 rollout。**
- 与 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md) 中同段工作对照阅读，避免与 WAM/评估/记忆类节点混淆。

## 流程总览

```mermaid
flowchart TD
  D["状态转移数据 D=(x,u,x')<br/>不需要触觉/力矩传感器"] --> FC["由数据得到净接触冲量观测<br/>F_c,data = M(v'-v) - F_s"]
  K["已知 M 与 F_s<br/>（手工或已学得的接触无关动力学）"] --> FC
  P["可学习参数化 φn_θ、φt_θ<br/>J = ∇q φ（反向传播求得）"] --> L
  FC --> L["损失 L(θ,x,u,x')：对候选接触冲量 λ 求最小<br/>（凸规划，约束 λn≥0、‖λt‖≤λn）"]
  L --> C["四项代价：预测质量 / 接触激活 / 不穿透 / 最大耗散"]
  L --> G["灵敏度分析 (osqpth) 求梯度，更新 θ"]
  G --> P
  P --> T["测试：用接触仿真公式（Stewart-Trinkle）<br/>预测 F_net 并 rollout"]
```

图依据：论文 §4 Approach（Fig. 2 概述、§4.1 参数化、§4.2 损失）、§5.2 模型与 rollout。

## 核心信息

| 项 | 内容 |
|----|------|
| **路线** | 模型构建型 |
| **出处** | [arXiv:2009.11193](https://arxiv.org/abs/2009.11193) |
| **文内角色** | 结构化状态空间学习接触几何与物理约束的动力学；以预测精度与穿透检验为终点。 |

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 结论

**ContactNets 在六路线框架下的读法：先看预测输出被谁消费，再看是否改善真实行动——而非只看网络新旧或画面观感。**

- 归入 **模型构建型** 的判断标准是 **闭环职责**，不是模型架构标签。
- 与同路线邻接工作对照时，优先比较 **动作条件性、物理一致性与部署接口**。
- 细节数字与开源状态以原文为准；本页服务图谱导航与交叉引用。

## 实验与评测

- **本页无量化数字**：六路线综述只给出该工作在 taxonomy 中的定位，未转述实验表格；成功率、消融与实机协议以 [arXiv:2009.11193](https://arxiv.org/abs/2009.11193) 为准。
- **该路线该看的指标**：长程预测误差与漂移、物理一致性（穿模 / 能量 / 接触是否自洽）。
- **综述的评价取向**：按文内判断「评价从画质转向行动效用」，读实验时先问预测是否改善了真实执行，再看画面观感（见 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)）。

## 与其他工作对比

- **同路线邻接工作**（综述 **模型构建型** 段）：[GAIA-1](./paper-gaia1.md)、[Genie](./paper-sa-2402-15391-genie-generative-interactive-environments.md)。
- **对照要点**：ContactNets 验证的是 **接触动力学的物理参数**，视频生成路线验证的是 **画面可交互性**；同属「开发时验证预测器本身」，但被验证的对象不是一类量，不能用同一套指标横比。
- **跨路线区分**：模型构建型的闭环职责是「开发时验证预测器本身」；与其他路线的分界是 **预测结果被谁消费**，不是模型架构或参数量。定量对照回到各自原文，本页不做跨论文数字拼接。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [Model-Based RL（基于模型的强化学习）](../methods/model-based-rl.md) — 结构化接触动态可作为学习控制的模型背景；本文以预测与穿透检查为终点，并不等于已验证策略学习效果。

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [模型构建型 分类 hub](../overview/embodied-wm-route-model-building.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)

## 参考来源

- [contactnets_arxiv_2009_11193](../../sources/papers/contactnets_arxiv_2009_11193.md)
- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)
- [arXiv PDF](https://arxiv.org/pdf/2009.11193)：已通读方法部分（实验与附录以略读为准）：§4 Approach、§5 Experimental procedure、§6 Results、§7 Conclusion（§1–§3 与附录未细读）

## 推荐继续阅读

- [arXiv:2009.11193](https://arxiv.org/abs/2009.11193)

- 核对（2026-11-02）：原 arXiv 编号 2011.08903 对应的是另一篇论文，已按 arXiv 官方记录（API 标题、作者、提交日期）更正为 2009.11193。
