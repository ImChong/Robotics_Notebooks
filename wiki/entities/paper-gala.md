---
type: entity
tags:
  - paper
  - vla
  - latent-action
  - cross-embodiment
  - manipulation
status: complete
updated: 2027-01-02
arxiv: "2609.21948"
related:
  - ../overview/contact-rich-sim-10-papers-technology-map.md
  - ../concepts/sim2real.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/gala_arxiv_2609_21948_fulltext_audit_20261212.md
  - ../../sources/papers/gala_arxiv_2609_21948.md
  - ../../sources/sites/gala.md
  - ../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md
summary: "GALA（arXiv:2609.21948）：UEMR 把 3D 末端几何运动纳入 latent action 预训练；RoboCasa-GR1 68.3%、真机四任务平均 75.5%，移除 UEMR 后真机降至 68.5%。"
original:
  - ../../sources/papers/gala_arxiv_2609_21948_fulltext_audit_20261212.md
authors:
  - "Yichen Liu"
  - "Puzhen Yuan"
  - "Xiang Zhu"
  - "Yanjiang Guo"
  - "Jianyu Chen"
institutions: [tsinghua, shanghai-pil]
---

# GALA（arXiv:2609.21948）

**GALA**（*GALA: Geometry-Aware Latent Action Modeling for Vision-Language-Action Model Pretraining across Embodiments*，[arXiv:2609.21948](https://arxiv.org/abs/2609.21948)）来自 [具身智能小站 10 篇盘点](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)（策展档位：**跟进**）。

> 署名核对（2027-01-02）：[arXiv:2609.21948v1 作者元数据](https://arxiv.org/abs/2609.21948v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.21948v1) 中明确匹配的已注册机构：Tsinghua University、Shanghai Qi Zhi Institute。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**UEMR 把 3D 末端几何运动纳入 latent action 预训练；RoboCasa-GR1 68.3%、真机四任务平均 75.5%，移除 UEMR 后真机降至 68.5%。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| RL | Reinforcement Learning | 强化学习 |
| SR | Success Rate | 任务成功率 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |
| WAM | World-Action Model | 联合未来观测与动作的策略 |

## 为什么重要

- 公众号将本文归入「接触丰富操作为何总在仿真里失真」专题；跟进档位。
- **清华大学；上海期智研究院**；开源结论：**待发布**（步骤 2.5，2026-09-21）。
- 跨形态 VLA 预训练时图像 latent 常丢手指/夹爪细粒度几何；GALA 用 UEMR 对齐几何与场景动态。

## 流程总览

```mermaid
flowchart TD
    A["多形态数据：人手 / 灵巧手 / 夹爪"] --> B["End-effector 点云 N=1024<br/>人手：WiLoR+MANO；机器人：URDF/MJCF 正运动学"]
    A --> C["起止帧 RGB (I_s, I_g) + 语言指令"]
    C --> D["Visual Encoder：DINOv2 + SigLIP"]
    B --> E["Geometric Encoder：Point Transformer V3"]
    D --> F["共享 Spatio-Temporal Transformer"]
    E --> F
    F --> G["EMA-VQ 离散化：Visual / Geometric Latent Action"]
    G --> H["共享 Geometric Decoder 重建目标点云（Chamfer Distance）"]
    G --> I["Stage-1 产出：冻结的 GALA latent"]
    I --> J["VLA 协同训练（GR00T 架构）：VLM + 可学习 bridge tokens"]
    J --> K["自回归预测 Visual / Geometric latent action（交叉熵）"]
    J --> L["共享 DiT Action Expert（flow matching）"]
    L --> M["Embodiment-specific Action Heads：Human / Dexhand / Gripper"]
    M --> N["各形态原生动作空间 action chunk"]
```

图依据：论文 §III-A / §III-B、Fig. 2 / Fig. 3。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.21948](https://arxiv.org/abs/2609.21948) |
| **开源** | **待发布** |
| **策展摘要** | UEMR 把 3D 末端几何运动纳入 latent action 预训练；RoboCasa-GR1 68.3%、真机四任务平均 75.5%，移除 UEMR 后真机降至 68.5%。 |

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
| [10 篇技术地图](../overview/contact-rich-sim-10-papers-technology-map.md) | 同批次横向对照入口：本文列 **跟进** 档位 |

## 结论

**GALA 代表「跟进」档位的 vla 方向样本——部署前以开源状态与评测协议为准绳。**

1. 开源状态：**待发布**；勿凭 PDF 臆断可复现性。
2. 与同专辑 [RAPID](./paper-rapid-vlm-rl.md) / [GALA](./paper-gala.md) / [CRISP](./paper-crisp.md) 形成「并行奖励 → 跨形态表征 → 接触仿真」阅读链。
3. 若做工程选型，先对齐传感器栈、仿真器与任务是否匹配文内设定。
4. 关注项目页/arXiv 版本更新与代码发布。

## 关联页面

- [contact-rich-sim-10-papers-technology-map](../overview/contact-rich-sim-10-papers-technology-map.md)
- [sim2real](../concepts/sim2real.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)

## 工程实践

验证跨本体表征时至少分三步：先测异本体几何动作配对，再锁定 VLA 骨干与训练数据做 GR-1 模拟对照，最后做真实机器人重复试验。用共享运动几何表示跨人手、灵巧手、夹爪，是表示层假设，不是直接映射关节或共享可执行力矩。

## 局限与风险

不把动作空间泛化读成硬件安全或任意新手型泛化。论文 Table III（仅 GR-1）为 55.7%，Table IV（多本体联合）为 68.3%，Table V（四项真机、每项 50 次）平均 75.5%；相应对照 HARP-VLA 为 71.5%。三组结果不是同分布增量；真机数据按作者协议收集，未做本地复现。

## 参考来源
- [gala_arxiv_2609_21948.md](../../sources/papers/gala_arxiv_2609_21948.md)
- [wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)
- [arXiv:2609.21948](https://arxiv.org/abs/2609.21948)
- [arXiv PDF](https://arxiv.org/pdf/2609.21948)：已通读方法部分（实验与附录以略读为准）：§III-A Geometry-Aware Latent Action Model、§III-B VLA Co-Training、§IV 实验设定

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.21948)
- [10 篇技术地图](../overview/contact-rich-sim-10-papers-technology-map.md)
