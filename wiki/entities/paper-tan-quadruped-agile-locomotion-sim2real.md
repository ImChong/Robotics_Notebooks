---
type: entity
tags: [paper, sim2real, quadruped, domain-randomization]
status: complete
updated: 2027-01-02
arxiv: "1804.10332"
summary: "腿足 Sim2Real 经典流水线：电机辨识、时延补偿、动力学随机化与推力扰动。"
original: ../../sources/papers/freedof_sim2real_11_tan-quadruped-agile-locomotion-sim2real.md
sources:
  - ../../sources/papers/freedof_sim2real_11_tan-quadruped-agile-locomotion-sim2real.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
  - ../../sources/papers/rl_pd_action_interface_locomotion.md
related:
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
  - ./paper-raibo2-marathon-energy-efficient-quadruped.md
  - ../queries/legged-humanoid-rl-pd-gain-setting.md
  - ../entities/paper-quadruped-torque-control-rl.md
  - ../tasks/locomotion.md
authors:
  - "Jie Tan"
  - "Tingnan Zhang"
  - "Erwin Coumans"
  - "Atil Iscen"
  - "Yunfei Bai"
  - "Danijar Hafner"
  - "Steven Bohez"
  - "Vincent Vanhoucke"
institutions: [google, google-deepmind]
---

# Sim-to-real: learning agile locomotion for quadruped robots

**Sim-to-real: learning agile locomotion for quadruped robots**（[arXiv:1804.10332](https://arxiv.org/abs/1804.10332)）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[11/44]**，归类 **域随机化**。

> 署名核对（2027-01-02）：[arXiv:1804.10332v2 作者元数据](https://arxiv.org/abs/1804.10332v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/1804.10332v2) 中明确匹配的已注册机构：Google Brain、Google DeepMind。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

腿足 Sim2Real 经典流水线：电机辨识、时延补偿、动力学随机化与推力扰动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机 |
| DR | Domain Randomization | 域随机化 |
| RSS | Robotics: Science and Systems | 机器人科学系统会议 |

## 为什么重要

- 文内第三篇打底；展示 DR 与 SysID 组件如何组合成可部署四足系统。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **域随机化** 节点。
- 开源结论：**待核实**（步骤 2.5，2026-09-20）。

## 流程总览

```mermaid
flowchart TD
  subgraph SIM["仿真构建（§V-A）"]
    S1["拆机实测尺寸与质量，建 URDF<br/>惯量按均匀密度估计"] --> S2["理想直流电机执行器模型<br/>+ 分段线性转矩-电流关系"]
    S2 --> S3["延迟模型：观测历史线性插值"]
  end
  subgraph ROB["鲁棒训练（§V-B）"]
    R1["每个 episode 随机化动力学参数（表 I）"]
    R2["每 200 步对机身施加随机扰动力"]
    R3["紧凑观测：roll、pitch、角速度、8 个电机角"]
  end
  S3 --> T["PyBullet 中用 PPO 训练<br/>a(t,o) = ā(t) + π(o)"]
  R1 --> T
  R2 --> T
  R3 --> T
  T --> D["部署：Minitaur 传感器经 STM32 回传 Jetson TX2<br/>神经网络推理，动作回传微控制器，约 150-200Hz"]
  D --> L["腿空间动作 (swing, extension) 映射为电机角<br/>PD 位置控制"]
```

图依据：论文 §III、§IV-B/D、§V（Fig. 2、Fig. 3、式 (3)–(7)、表 I）。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | RSS 2018 |
| **文内章节** | 域随机化 |
| **要点** | 多阶段校准 + 随机化 + RL 训练；强调工程模块顺序。 |
| **开源** | **待核实** |

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [11/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是「多阶段校准 + 随机化 + RL 训练；强调工程模块顺序」，对应证据是逐步加入校准 / 随机化 / 延迟建模各模块后的真机迁移成功率阶梯——**消融顺序本身就是结论**。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **域随机化**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 「模块顺序」结论可迁移到其他平台；但具体成功率与文内四足平台绑定，不可直接横比。 |
| **开源状态** | **待核实** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**DR 不是单点技巧，而是与辨识、时延补偿绑定的系统配方。**

1. 文内角色：域随机化 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：多阶段校准 + 随机化 + RL 训练；强调工程模块顺序。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。


## 源码运行时序图

**不适用（待核实）** — 截至 2026-09-20 以项目页/论文 Code availability 为准；入库未核验可运行入口。
## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 动力学随机化与扰动需和策略采样训练一起核对，不能脱离校准流程比较迁移表现。
- [Joint Actuator Parameter Identification（关节执行器参数辨识）](../methods/joint-actuator-parameter-identification.md) — 电机辨识为仿真模型提供参数，需与时延补偿和后续随机化分开验收。

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [freedof_sim2real_11_tan-quadruped-agile-locomotion-sim2real.md](../../sources/papers/freedof_sim2real_11_tan-quadruped-agile-locomotion-sim2real.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)
- [RL+PD 动作接口与增益设计论文索引](../../sources/papers/rl_pd_action_interface_locomotion.md)
- [arXiv PDF](https://arxiv.org/pdf/1804.10332)：已通读方法部分（实验与附录以略读为准）：§III 平台与仿真、§IV 控制器学习、§V 缩小现实差距

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/1804.10332)
- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
