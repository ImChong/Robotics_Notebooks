---
type: entity
tags:
  - paper
  - wam
  - cross-embodiment
  - manipulation
  - zero-shot
status: complete
updated: 2027-01-02
arxiv: "2609.21983"
related:
  - ../overview/contact-rich-sim-10-papers-technology-map.md
  - ../concepts/sim2real.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
original:
  - ../../sources/papers/skelwam_arxiv_2609_21983.md
sources:
  - ../../sources/papers/skelwam_arxiv_2609_21983.md
  - ../../sources/sites/skelwam.md
  - ../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md
summary: "SkelWAM（arXiv:2609.21983）：25-D skeleton state（中心线 + TCP + 夹爪）跨形态共享；LIBERO-Cross10 零样本 43.3%，相对最佳 baseline +36.2 pp。"
authors:
  - "Pengjun Niu"
  - "Yujia Xie"
  - "Rui Peng"
  - "Hang Zhao"
  - "Ke Liu"
institutions: [pku, tsinghua]
---

# SkelWAM（arXiv:2609.21983）

**SkelWAM**（*SkelWAM: A Skeleton-Guided World-Action Model for Zero-Shot Cross-Embodiment Manipulation*，[arXiv:2609.21983](https://arxiv.org/abs/2609.21983)）来自 [具身智能小站 10 篇盘点](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)（策展档位：**扫读**）。

> 署名核对（2027-01-02）：[arXiv:2609.21983v1 作者元数据](https://arxiv.org/abs/2609.21983v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.21983v1) 中明确匹配的已注册机构：Peking University、Tsinghua University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**25-D skeleton state（中心线 + TCP + 夹爪）跨形态共享；LIBERO-Cross10 零样本 43.3%，相对最佳 baseline +36.2 pp。**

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
- **北京大学；清华大学；Feagine**；开源结论：**待发布**（步骤 2.5，2026-09-21）。
- 跨形态迁移时视觉与动作几何同时变；SkelWAM 用显式骨架几何连接感知与控制。

## 流程总览

```mermaid
flowchart TD
    subgraph 源["仅源形态训练（Stage A / B）"]
        A["源形态示范 Ds<br/>外部 + 腕部图像、原生状态与动作、语言"] --> B["编码器 Er：原生坐标 → 25-D canonical skeleton 状态 z<br/>中心线 6 采样点 + task-frame TCP 位置 + 6-D 朝向 + 夹爪指令"]
        A --> C["视觉规范化 Vr：遮蔽原生机器人并填充背景<br/>外部视角画六点中心线，腕部视角画平行夹爪骨架"]
        B --> C
        C --> D["30 层 Video Expert + 30 层 Action Expert<br/>diffusion-transformer，初始化自 Wan2.2"]
        B --> D
        D --> E["Stage A：视频预测 + 25-D 骨架动作联合训练<br/>Stage B：冻结 Video Expert，flow matching 预测 24 维几何<br/>+ 夹爪切换事件头（是否切换、首次切换时刻）"]
    end
    E --> F["共享策略 πθ（权重在目标形态上冻结）"]
    subgraph 目标["目标形态部署（零样本）"]
        G["目标机器人观测 + 反馈状态<br/>规范化遮蔽/投影，同一 Vr"] --> H["Video Expert 编码当前观测一次<br/>缓存 K/V 条件化 Action Expert"]
        F --> H
        H --> I["32×25 骨架动作块<br/>每块至多一次夹爪切换"]
        I --> J["解码器 Dr：优先 TCP 位姿与夹爪指令，受原生限位/可行性约束<br/>刚性臂用约束 IK，连续体臂用 PCC 参数；加姿态与连续性正则"]
        J --> K["原生控制执行前缀<br/>receding-horizon：更新状态后重新规划"]
        K --> G
    end
```

图依据：论文 §III-A–E（Fig. 2、Eq. 1–5）

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.21983](https://arxiv.org/abs/2609.21983) |
| **开源** | **待发布** |
| **策展摘要** | 25-D skeleton state（中心线 + TCP + 夹爪）跨形态共享；LIBERO-Cross10 零样本 43.3%，相对最佳 baseline +36.2 pp。 |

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

## 工程实践

- **部署与复现提示：** 使用本节点方法或资产前，请对照「参考来源」及关联页面核实代码/权重开放状态、评测设定与硬件约束。

## 结论

**SkelWAM 代表「扫读」档位的 wam 方向样本——部署前以开源状态与评测协议为准绳。**

1. 开源状态：**待发布**；勿凭 PDF 臆断可复现性。
2. 与同专辑 [RAPID](./paper-rapid-vlm-rl.md) / [GALA](./paper-gala.md) / [CRISP](./paper-crisp.md) 形成「并行奖励 → 跨形态表征 → 接触仿真」阅读链。
3. 若做工程选型，先对齐传感器栈、仿真器与任务是否匹配文内设定。
4. 关注项目页/arXiv 版本更新与代码发布。

## 局限与风险

- **适用边界：** 本页归纳受限于所引用原始论文、文档或开源仓库在入库时点披露的实验范围与实现公开度，跨任务/跨平台外推需补充独立验证。

## 关联页面

- [contact-rich-sim-10-papers-technology-map](../overview/contact-rich-sim-10-papers-technology-map.md)
- [sim2real](../concepts/sim2real.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)

## 参考来源

- [skelwam_arxiv_2609_21983.md](../../sources/papers/skelwam_arxiv_2609_21983.md)
- [wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md](../../sources/blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)
- [arXiv:2609.21983](https://arxiv.org/abs/2609.21983)
- [arXiv PDF](https://arxiv.org/pdf/2609.21983)：已通读方法部分（实验与附录以略读为准）：§III Method（A–E）

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.21983)
- [10 篇技术地图](../overview/contact-rich-sim-10-papers-technology-map.md)
