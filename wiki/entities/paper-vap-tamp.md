---
type: entity
tags: [paper, tamp, active-perception, vlm, iros-2026]
status: complete
updated: 2027-01-02
arxiv: "2604.26988"
summary: "VAP-TAMP（arXiv:2604.26988，IROS 2026 Full-Shift Co-Workers WS 最佳）：场景图 + PDDL TAMP，VLM 验证动作前后谓词并主动选视点；执行期意外检测与重规划；代码待发布。"
original: ../../sources/papers/vap_tamp_arxiv_2604_26988.md
sources:
  - ../../sources/papers/vap_tamp_arxiv_2604_26988.md
  - ../../sources/blogs/wechat_iros_2026_awards_9_papers_2026-10-02.md
related:
  - ../methods/trajectory-optimization.md
  - ../methods/vla.md
  - ../overview/iros-2026-awards-9-papers-technology-map.md
authors:
  - "Austine Oloo"
  - "Zainab Altaweel"
  - "Yohei Hayamizu"
  - "Peiqi Liu"
  - "Yan Ding"
  - "Saeid Amiri"
  - "Hao Yang"
  - "Andy Kaminski"
  - "Chad Esselink"
  - "Chris Paxton"
  - "Xiaohan Zhang"
  - "Shiqi Zhang"
institutions: [cmu, agility-robotics]
---

# VAP-TAMP（VLM-based Active Perception TAMP）

**Robot Planning and Situation Handling with Active Perception**（[arXiv:2604.26988](https://arxiv.org/abs/2604.26988)，[项目页](https://vap-tamp.github.io/vap-tamp/)，**IROS 2026** · **Full-Shift Robot Co-Workers Workshop 最佳论文**）提出 **VAP-TAMP**：在 **RGB-D + 自然语言目标** 下维护 **3D 地图、实例记忆与场景图**，转 **PDDL** 做集成任务–运动规划；执行中利用 **VLM** 在 **动作前后验证前置条件/效果**，视角不足时 **主动选视点**，失败则 **更新场景图并重规划**。

> 署名核对（2027-01-02）：[arXiv:2604.26988v1 作者元数据](https://arxiv.org/abs/2604.26988v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2604.26988v1) 中明确匹配的已注册机构：CMU、Agility Robotics。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**TAMP 不能只规划一次就盲执行——用动作知识提示 VLM 做「执行前验 + 执行后验 + 看不清就换角度」，才能把半开门、掉柠檬这类意外变成可恢复状态。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VAP-TAMP | VLM Active Perception TAMP | 本文框架名 |
| TAMP | Task and Motion Planning | 任务与运动联合规划 |
| VLM | Vision-Language Model | 视觉–语言模型谓词验证 |
| PDDL | Planning Domain Definition Language | 符号动作模型 |

## 为什么重要

- 纳入 [IROS 2026 九篇获奖盘点](../../sources/blogs/wechat_iros_2026_awards_9_papers_2026-10-02.md)。
- 代表 **IROS 2026** 上 **执行期 situation handling + 主动感知** 工程线（Ford / Agility 等参与）。
- **开源结论（2026-10-02）：待发布** — 项目页 **Code — Coming soon**。

## 流程总览

```mermaid
flowchart LR
  A[RGB-D + 语言目标] --> B[3D 地图 / 实例记忆]
  B --> C[场景图]
  C --> D[PDDL 规划]
  D --> E[执行动作]
  E --> F{VLM 验证前置/效果}
  F -->|不确定| G[主动选视点]
  G --> F
  F -->|失败| H[更新场景图 + 重规划]
  F -->|成功| E
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 实验与评测

- 仿真服务任务 + **移动操作平台** 真机（切柠檬、捡 firewood 等演示视频）。
- 项目页：相对基线 **更高成功率** 与 **可接受执行时间**（见 success rate / time 图）。

## 与其他工作对比

| 路线 | 执行期处理 | 与 VAP-TAMP 差异 |
|------|------------|------------------|
| **一次性 TAMP（开环执行）** | 不验证谓词 | 半开门、物体掉落等意外无法检测；VAP-TAMP 前后验 + 重规划 |
| **VLM 作一次性规划助手** | 只在规划前调用 | 无执行监控；VAP-TAMP 用 PDDL 动作知识约束 VLM 谓词验证 |
| **被动感知（固定视角）** | 视角不足即误判 | VAP-TAMP 主动选视点，详见 [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) |
| **[iFlax](./paper-iflax.md)**（同盘点） | 离散搜索空间剪枝学习 | 互补：VAP-TAMP 偏连续感知–规划–执行 |

## 结论

**VAP-TAMP 把 VLM 从「一次性规划助手」拉进 **闭环执行监控**** — 动作谓词结构化提示是降低幻觉验证的关键。

1. **前置/效果 VQA** 必须绑定 **PDDL 动作知识**，否则 VLM 输出不可审计。
2. **主动感知** 是成功率杠杆：半开门类失败多源于 **单次视角不够**。
3. 与 **iFlax** 对照：VAP-TAMP 强调 **连续感知–规划–执行**，iFlax 强调 **离散搜索空间剪枝学习**。
4. 代码发布前，复现难点在 **场景图–PDDL 同步** 与 **VLM 谓词模板**。


## 源码运行时序图

**不适用**（项目页代码 **Coming soon**，截至入库日无官方可运行仓库。）
## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [IROS 2026 九篇获奖地图](../overview/iros-2026-awards-9-papers-technology-map.md)
- [iFlax](./paper-iflax.md)
- [轨迹优化 / TAMP 方法页](../methods/trajectory-optimization.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)

- [机器人视觉感知流程](../methods/robot-visual-perception.md)：对照相关方法与适用场景。

## 参考来源

- [IROS 2026 九篇获奖盘点（公众号）](../../sources/blogs/wechat_iros_2026_awards_9_papers_2026-10-02.md)
- [VAP-TAMP sources 归档](../../sources/papers/vap_tamp_arxiv_2604_26988.md)

## 推荐继续阅读

- 项目页：<https://vap-tamp.github.io/vap-tamp/>
