---
type: entity
tags: [paper, world-models, survey-curated, embodied-wm-six-routes]
status: complete
updated: 2026-11-18
venue: curated

related:
  - ../overview/embodied-wm-six-routes-technology-map.md
  - ../overview/embodied-wm-route-evaluation.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
summary: "Veo World Simulator（具身世界模型六路线专题）：视频基础模型改造为机器人测试场：OOD 与安全红队。"
---

# Veo World Simulator

**Veo World Simulator** 收录于 [具身智能研究室 · 具身世界模型六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) **评估主导型** 段。本页为知识库 **策展编译** 详情节点；量化指标以原文 PDF / 项目页为准。

## 一句话定义

视频基础模型改造为机器人测试场：OOD 与安全红队。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 根据状态与动作预测未来观测/状态 |
| WAM | World Action Model | 联合未来与动作生成的具身策略 |
| MPC | Model Predictive Control | 滚动时域优化选动作 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 属于六路线 taxonomy 的 **评估主导型**：预测结果被用于 **外部策略在学习世界中考试，减少真机筛选。**
- 与 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md) 中同段工作对照阅读，避免与 WAM/评估/记忆类节点混淆。

## 核心信息

| 项 | 内容 |
|----|------|
| **路线** | 评估主导型 |
| **出处** | （策展文未给 arXiv；以原文为准） |
| **文内角色** | 视频基础模型改造为机器人测试场：OOD 与安全红队。 |

### 方法流程图

```mermaid
flowchart LR
    A["通用视频基础模型 (Veo)"] --> B["改造为机器人交互测试世界模拟器"]
    B --> C["构造分布外 (OOD) 与安全红队测试场景"]
    D["待评估外部机器人策略"] --> E["在学习世界中闭环执行考试"]
    C --> E
    E --> F["发现策略失效模式与安全边界"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：已核对当前来源归档，项目未提供经核验的可运行官方开源代码仓库与启动入口。

## 结论

**Veo World Simulator 在六路线框架下的读法：先看预测输出被谁消费，再看是否改善真实行动——而非只看网络新旧或画面观感。**

- 归入 **评估主导型** 的判断标准是 **闭环职责**，不是模型架构标签。
- 与同路线邻接工作对照时，优先比较 **动作条件性、物理一致性与部署接口**。
- 细节数字与开源状态以原文为准；本页服务图谱导航与交叉引用。

## 核心原理与机制

- **核心要点：** Veo World Simulator（具身世界模型六路线专题）：视频基础模型改造为机器人测试场：OOD 与安全红队。

## 实验与评测

- **本页无量化数字**：六路线综述只给出该工作在 taxonomy 中的定位，未转述实验表格；成功率、消融与实机协议以 [综述原文](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) 指向的论文 / 项目页为准。
- **该路线该看的指标**：与真机评测的排序一致性（相关系数 / 排名保序），而非画面逼真度。
- **综述的评价取向**：按文内判断「评价从画质转向行动效用」，读实验时先问预测是否改善了真实执行，再看画面观感（见 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)）。

## 与其他工作对比

- **同路线邻接工作**（综述 **评估主导型** 段）：[WorldGym](./paper-shenlan-wm-15-worldgym.md)、[WorldEval](./paper-sa-2505-19017-worldeval-world-model-as-real-world-robot-polici.md)、[GE-Sim 2.0](./ge-sim-2.md)。
- **对照要点**：Veo 走的是 **把通用视频基础模型改造成测试场**；WorldGym / GE-Sim 是 **面向机器人自建** 的评测世界。前者赢在场景与 OOD 覆盖，后者赢在动作接口与可控性。
- **跨路线区分**：评估主导型的闭环职责是「部署前让外部策略在学习出的世界里考试」；与其他路线的分界是 **预测结果被谁消费**，不是模型架构或参数量。定量对照回到各自原文，本页不做跨论文数字拼接。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 关联页面

- [Safe RL（安全强化学习）](../methods/safe-rl.md) — 对照生成式红队测试与安全约束训练的职责；发现失败场景不等于给出安全保证。

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [评估主导型 分类 hub](../overview/embodied-wm-route-evaluation.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)

## 参考来源

- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)

## 推荐继续阅读

- [具身世界模型六路线原文](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ)
