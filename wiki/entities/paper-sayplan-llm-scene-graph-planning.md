---
type: entity
tags: [paper, world-models, survey-curated, embodied-wm-six-routes]
status: complete
updated: 2026-12-10
arxiv: "2307.06135"
related:
  - ../overview/embodied-wm-six-routes-technology-map.md
  - ../overview/embodied-wm-route-context.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
sources:
  - ../../sources/papers/sayplan_arxiv_2307_06135.md
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
summary: "SayPlan（具身世界模型六路线专题）：从大型场景图检索任务子图并用符号约束检查计划。"
original: ../../sources/papers/sayplan_arxiv_2307_06135.md
---

# SayPlan

**SayPlan** 收录于 [具身智能研究室 · 具身世界模型六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) **上下文主导型** 段。本页为知识库 **策展编译** 详情节点；量化指标以原文 PDF / 项目页为准。

## 一句话定义

从大型场景图检索任务子图并用符号约束检查计划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 根据状态与动作预测未来观测/状态 |
| WAM | World Action Model | 联合未来与动作生成的具身策略 |
| MPC | Model Predictive Control | 滚动时域优化选动作 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 属于六路线 taxonomy 的 **上下文主导型**：预测结果被用于 **持续维护可查询世界状态与记忆（World Proxy）。**
- 与 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md) 中同段工作对照阅读，避免与 WAM/评估/记忆类节点混淆。

## 流程总览

```mermaid
flowchart TD
    G["完整 3D 场景图 G<br/>楼层 / 房间 / 资产 / 物体"] --> COL["collapse：仅暴露顶层（楼层节点）得到 G′"]
    I["自然语言任务指令 I"] --> S1
    COL --> S1
    subgraph SS["阶段一：Semantic Search"]
        S1["LLM（提示 P + G′ + I）<br/>输出 expand / contract 指令与节点名"] --> SIM1["Scene Graph Simulator 执行<br/>expand / contract，返回更新后的 G′"]
        SIM1 -->|"继续探索（已展开节点列表作 Memory）"| S1
    end
    S1 -->|"terminate：任务相关子图已找全"| SUB["任务相关子图 G′"]
    subgraph RP["阶段二：Iterative Replanning"]
        P1["LLM 生成高层计划<br/>节点级 goto / pickup 等动作"] --> PP["路径规划器（如 Dijkstra）<br/>补全节点间导航路径"]
        PP --> V["Scene Graph Simulator：verify_plan<br/>前向仿真检查谓词 / 状态 / affordance"]
        V -->|"失败：文字反馈"| P1
    end
    SUB --> P1
    V -->|"success"| OUT["可执行计划"]
    OUT --> LL["低层视觉接地运动规划执行"]
```

图依据：论文 §3.3 / Fig.1 / Algorithm 1

## 核心信息

| 项 | 内容 |
|----|------|
| **路线** | 上下文主导型 |
| **出处** | [arXiv:2307.06135](https://arxiv.org/abs/2307.06135) |
| **文内角色** | 从大型场景图检索任务子图并用符号约束检查计划。 |

## 结论

**SayPlan 在六路线框架下的读法：先看预测输出被谁消费，再看是否改善真实行动——而非只看网络新旧或画面观感。**

- 归入 **上下文主导型** 的判断标准是 **闭环职责**，不是模型架构标签。
- 与同路线邻接工作对照时，优先比较 **动作条件性、物理一致性与部署接口**。
- 细节数字与开源状态以原文为准；本页服务图谱导航与交叉引用。

## 实验与评测

- **本页无量化数字**：六路线综述只给出该工作在 taxonomy 中的定位，未转述实验表格；成功率、消融与实机协议以 [arXiv:2307.06135](https://arxiv.org/abs/2307.06135) 为准。
- **该路线该看的指标**：长时 / 多阶段任务成功率，以及记忆或场景图规模与检索开销的关系。
- **综述的评价取向**：按文内判断「评价从画质转向行动效用」，读实验时先问预测是否改善了真实执行，再看画面观感（见 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)）。

## 与其他工作对比

- **同路线邻接工作**（综述 **上下文主导型** 段）：[ConceptGraphs](./paper-conceptgraphs-open-vocabulary-3d-scene.md)、[RoboMemory](./paper-robomemory-multi-type-embodied-memory.md)。
- **对照要点**：SayPlan 消费的是 **已建好的场景图**，贡献在把大图折叠到 LLM 上下文里做规划；RoboMemory 的记忆不止空间语义，还含时间与任务经历——读时先分清「记住了什么」。
- **跨路线区分**：上下文主导型的闭环职责是「持续运行维护 World Proxy 的状态与记忆」；与其他路线的分界是 **预测结果被谁消费**，不是模型架构或参数量。定量对照回到各自原文，本页不做跨论文数字拼接。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：已核对 arXiv:2307.06135 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [上下文主导型 分类 hub](../overview/embodied-wm-route-context.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：对照结合场景图子图检索、符号约束校验与文本反馈迭代重规划的智能体规划闭环。

## 参考来源

- [sayplan_arxiv_2307_06135](../../sources/papers/sayplan_arxiv_2307_06135.md)
- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)
- [arXiv PDF](https://arxiv.org/pdf/2307.06135)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§3（问题定义、3DSG 与场景图模拟器、Semantic Search、Iterative Replanning、Algorithm 1）、§4 实验设置

## 推荐继续阅读

- [arXiv:2307.06135](https://arxiv.org/abs/2307.06135)

- 核对（2026-11-02）：原 arXiv 编号 2307.01871 对应的是另一篇论文，已按 arXiv 官方记录（API 标题、作者、提交日期）更正为 2307.06135。

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2307.06135](https://arxiv.org/abs/2307.06135)。
- **项目或官方发布入口：** [项目页](https://sayplan.github.io)。
- **清单记录：** `survey_ax_2307_06135`；本次仅补充身份与链接，未重新通读或核验已有结论。
