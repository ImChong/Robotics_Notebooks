---
type: entity
tags:
  - paper
  - value-function
  - long-horizon
  - manipulation
  - bimanual
status: complete
updated: 2027-01-02
arxiv: "2609.22085"
related:
  - ../overview/contact-rich-sim-10-papers-technology-map.md
  - ../concepts/sim2real.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
original: ../../sources/papers/last500-20261212-583.md
sources:
  - ../../sources/papers/last500-20261212-583.md
  - ../../sources/papers/seeq_arxiv_2609_22085.md
  - ../../sources/sites/seeq.md
  - ../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md
summary: "SeeQ（arXiv:2609.22085）：Q 函数先预测当前子任务再估短时域 TD 价值，对 π₀.₅ base policy 做 best-of-N 排序；四真机双臂任务 24 次试验均有提升。"
authors:
  - "Saksham Singh"
  - "Zheyuan Hu"
  - "Max Sobol Mark"
  - "Jeffrey Yu"
  - "Zackory Erickson"
  - "Aviral Kumar"
---

# SeeQ（arXiv:2609.22085）

**SeeQ**（*SeeQ: Training Generalist Value Functions for Long-Horizon Robotic Manipulation*，[arXiv:2609.22085](https://arxiv.org/abs/2609.22085)）来自 [具身智能小站 10 篇盘点](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)（策展档位：**扫读**）。

> 署名核对（2027-01-02）：[arXiv:2609.22085v3 作者元数据](https://arxiv.org/abs/2609.22085v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**Q 函数先预测当前子任务再估短时域 TD 价值，对 π₀.₅ base policy 做 best-of-N 排序；四真机双臂任务 24 次试验均有提升。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| RL | Reinforcement Learning | 强化学习 |
| SR | Success Rate | 任务成功率 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |
| WAM | World-Action Model | 联合未来观测与动作的策略 |

## 为什么重要

- 公众号将本文归入「接触丰富操作为何总在仿真里失真」专题；扫读档位。
- **卡内基梅隆大学（CMU）**；开源结论：**待发布**（步骤 2.5，2026-09-21）。
- 稀疏任务级奖励下直接学 Q 需长时域信用分配；SeeQ 把价值学习拆到活跃子任务。

## 流程总览

```mermaid
flowchart TD
    subgraph 训练["训练（§3，Fig. 2）"]
        A["离线机器人轨迹 Dpre<br/>每条轨迹带任务指令 l 与子任务片段标注"] --> B["PaliGemma VLM backbone 的 Q 函数<br/>输入：多视角 RGB + 任务 + 动作块"]
        B --> C["自回归文本解码当前活跃子任务<br/>Lsubtask：next-token 预测损失（监督信号为真值子任务）"]
        B --> D["线性头预测子任务级 Q 值<br/>训练时以真值子任务为条件"]
        E["TD-BoN 备份：从 πbase 采样 N 个动作块<br/>取目标网络 Q 值最高者；不跨子任务边界 bootstrap"] --> D
        C --> F["LSeeQ = LTD + λsubtask · Lsubtask"]
        D --> F
    end
    F --> G["先在 RoboCOIN 双臂数据上预训练<br/>再在各目标任务数据上微调"]
    subgraph 推理["测试时 policy steering"]
        H["当前状态 st + 任务指令 l"] --> I["SeeQ 先文本解码活跃子任务"]
        H --> J["πbase 提出 N 个候选动作块"]
        I --> K["Q(s, a, l, 子任务) 为每个候选打分"]
        J --> K
        K --> L["执行得分最高的动作块"]
    end
    G --> K
```

图依据：论文 §2–§3（Fig. 2、Eq. 2–6）、§4 Implementation setup

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.22085](https://arxiv.org/abs/2609.22085) |
| **开源** | **待发布** |
| **策展摘要** | Q 函数先预测当前子任务再估短时域 TD 价值，对 π₀.₅ base policy 做 best-of-N 排序；四真机双臂任务 24 次试验均有提升。 |

## 源码运行时序图

**不适用**（截至 2026-09-21 项目页/arXiv 未发布可运行官方代码，或仓库尚无可辨识训练/推理入口）。

## 实验与评测

- 定量指标与 baseline 协议以 arXiv PDF 与项目页为准；本页为清单级摘要。
- 读法：先确认任务设定（仿真/真机、传感器、成功定义）再对比 headline 数字。

## 与其他工作对比

> 本页为清单级摘要，下表只做**定位对照**；数字未与下列各页核对同一评测协议，不可横比。

| 对照 | 差异读法 |
|------|----------|
| [RAPID](./paper-rapid-vlm-rl.md) | 同专辑 **深读** 档：并行仿真 + VLM 奖励管线，关注训练吞吐与 API 成本 |
| [CRISP](./paper-crisp.md) | 同专辑 **跟进** 档：接触仿真几何与求解器，关注 peg-in-hole/装配物理准确性 |
| [10 篇技术地图](../overview/contact-rich-sim-10-papers-technology-map.md) | 同批次横向对照入口：本文列 **扫读** 档位 |

## 结论

**SeeQ 代表「扫读」档位的 value-function 方向样本——部署前以开源状态与评测协议为准绳。**

1. 开源状态：**待发布**；勿凭 PDF 臆断可复现性。
2. 与同专辑 [RAPID](./paper-rapid-vlm-rl.md) / [GALA](./paper-gala.md) / [CRISP](./paper-crisp.md) 形成「并行奖励 → 跨形态表征 → 接触仿真」阅读链。
3. 若做工程选型，先对齐传感器栈、仿真器与任务是否匹配文内设定。
4. 关注项目页/arXiv 版本更新与代码发布。

## 关联页面

- [contact-rich-sim-10-papers-technology-map](../overview/contact-rich-sim-10-papers-technology-map.md)
- [sim2real](../concepts/sim2real.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-583.md)

- [seeq_arxiv_2609_22085.md](../../sources/papers/seeq_arxiv_2609_22085.md)
- [wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)
- [arXiv:2609.22085](https://arxiv.org/abs/2609.22085)
- [arXiv PDF](https://arxiv.org/pdf/2609.22085)：已通读方法部分（实验与附录以略读为准）：§2 Preliminaries、§3 SeeQ、§4 Implementation setup

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.22085)
- [10 篇技术地图](../overview/contact-rich-sim-10-papers-technology-map.md)


## 原文边界核对

表 1 的策略 steering 是每任务 24 回合；衣服挂放从 10/24 到 22/24，盖盒从 10/24 到 15/24。

价值模型辅助决策的增益随任务不同，不能把排序好看当作单独闭环控制器。

## 工程实践

价值模型辅助决策的增益随任务不同，不能把排序好看当作单独闭环控制器。


## 局限与风险

价值模型辅助决策的增益随任务不同，不能把排序好看当作单独闭环控制器。
