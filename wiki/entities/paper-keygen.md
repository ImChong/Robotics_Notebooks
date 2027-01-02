---
type: entity
tags: [paper, manipulation, keypoints, diffusion-policy, generalization]
status: complete
updated: 2027-01-02
arxiv: "2609.28818"
related:
  - ../overview/embodied-research-12-papers-recover-wam-technology-map.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/next-inbound-health-20261212-229.md
sources:
  - ../../sources/papers/next-inbound-health-20261212-229.md
  - ../../sources/papers/keygen_arxiv_2609_28818.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md
summary: "KeyGen（2609.28818）：点云无监督 3D 关键点 + 物体中心几何条件化扩散策略，测类别内新实例泛化。"
authors:
  - "Shuxin Cao"
  - "Liquan Wang"
  - "Masoud Moghani"
  - "Benjamin Joffe"
  - "Animesh Garg"
institutions: [georgia-tech, utoronto]
---

# KeyGen

**KeyGen: Unsupervised Keypoint based Object-Centric Representations for Category-Level Policy Generalization**（[arXiv:2609.28818](https://arxiv.org/abs/2609.28818)，[项目页](https://robo-keygen.github.io/)）收录自 [具身智能小站 12 篇盘点（恢复/WAM 专题）](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md)。

> 署名核对（2027-01-02）：[arXiv:2609.28818v1 作者元数据](https://arxiv.org/abs/2609.28818v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.28818v1) 中明确匹配的已注册机构：Georgia Institute of Technology、University of Toronto。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**从点云学规范化关键点表征，为 manipulation 策略提供 object-centric 条件以实现 category-level 泛化。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SR | Success Rate | 任务成功率 |
| WAM | World Action Model | 联合预测未来观测与动作 |
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| RL | Reinforcement Learning | 强化学习 |

## 为什么重要

- 纳入 [12 篇技术地图](../overview/embodied-research-12-papers-recover-wam-technology-map.md) 与同期失败恢复、异步 WAM、接触感知、持续学习、安全 RL 条目横向对照。
- 步骤 2.5 开源结论：**待发布**。

## 流程总览

```mermaid
flowchart TD
    subgraph KP["关键点检测器预训练（自监督，§III-A）"]
        SCANS["同一物体的两个随机局部扫描 Pa, Pb"] --> CAN["类别专属规范朝向分类器（24 元八面体群，ShapeNet 上训练）对齐到共享规范系"]
        CAN --> DET["关键点检测器 F：每视角 K 个关键点，表示为输入点的凸组合"]
        DET --> LOSS["Ltotal = 分离 Lsep + 启发式 Lheur（贴合表面与覆盖）+ 跨视角一致 Lcons"]
    end
    subgraph POL["策略学习与推理（§III-B）"]
        CAM["四个标定相机的 RGB-D"] --> SEG["GroundingDINO + SAM 按任务提示分割 → 用掩码滤深度 → 多视角融合"]
        SEG --> PC["物体中心点云 Pt"]
        PC --> KPT["预训练检测器：规范对齐 → 预测关键点 → 反投影回原视角，得 Kt"]
        PC --> EPC["PointNet 点云编码器 z_pc"]
        KPT --> EKP["关键点编码器 z_kp"]
        PRO["机器人本体状态 St"] --> EPR["本体 token c"]
        EPC --> DIFF
        EKP --> DIFF
        EPR --> DIFF
        DIFF["条件 DDPM 扩散策略：噪声预测网络 ε_θ 以 z_pc、z_kp、c 为条件"] --> ACT["从高斯噪声迭代去噪，输出整段动作轨迹"]
    end
    LOSS -.->|"预训练检测器（推理时固定使用）"| KPT
```

图依据：论文 §III-A、§III-B / Fig.2、Fig.3

## 核心信息

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.28818](https://arxiv.org/abs/2609.28818) |
| **项目页** | https://robo-keygen.github.io/ |
| **代码** | — |
| **开源** | **待发布** |

## 实验与评测（公众号口径）

- 指标与数字以 [公众号盘点](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md) 与 **原文 PDF** 为准；读复现前核对仿真/真机与 attempt 定义。


## 源码运行时序图

**不适用**（无统一官方入口或未开源）。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [Diffusion Policy](./paper-diffusion-policy.md) | 动作 chunk 去噪的基线范式；KeyGen 在其条件端换成 **物体中心几何**（关键点）以追求类别内泛化 |
| [DP3](./painode-209-3ddiffusionpolicydp3.md) | 同为 **点云条件扩散策略**；DP3 直接用点云表征，KeyGen 先做 **无监督 3D 关键点 + 规范化**，把条件压成 object-centric 结构 |
| [SimToolReal](simtoolreal.md) | 同属 **object-centric policy**：SimToolReal 面向灵巧工具的零样本 sim2real；KeyGen 面向 **category-level 新实例** 泛化 |
| [AnyBody](./paper-anybody-keypoint-humanoid-control.md) | 同为 **关键点条件化**，但 AnyBody 的关键点是 **人形身体稀疏关键点**（全身意图）；KeyGen 的关键点在 **被操作物体** 上 |
| [KnowBody](./paper-knowbody.md) | 同期「改条件化」条目：KnowBody 给冻结 VLM 补 **身体关系模型**；KeyGen 给策略补 **物体几何表征** |

## 结论

**总判：KeyGen 适合作为「从点云学规范化关键点表征，为 manipulation 策略提供 object-centric 条件以实现 catego…」方向的入口页；机制细节以 arXiv 与项目页为准。**

1. 与 [12 篇技术地图](../overview/embodied-research-12-papers-recover-wam-technology-map.md) 对照，避免与其它 arXiv 混淆。
2. 开源为 **待发布** 时从项目页/GitHub 再核实一次再写复现计划。
3. 涉及异步 WAM 或恢复评测时，同时记录 **正常起点 SR** 与 **偏差后恢复率**（若适用）。

## 工程实践

统一可见／未见对象类别与扰动配置，按任务分开记录成功率。

## 局限与风险

类别内留出实例与彻底未见任务不是同一层级，不能把前者称为任意物体迁移。

### 原文核对：证据与适用边界

每种策略用一件对象训练，每配置评估 20 回合；Hard 同时改变位置和朝向，而 Easy 主要改变位置。

类别内留出实例与彻底未见任务不是同一层级，不能把前者称为任意物体迁移。

## 关联页面

- [扩散策略](../methods/diffusion-policy.md) — 延伸阅读，生成条件动作。
- [具身研究 12 篇（恢复/WAM）技术地图](../overview/embodied-research-12-papers-recover-wam-technology-map.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next-inbound-health-20261212-229.md)

- [论文归档](../../sources/papers/keygen_arxiv_2609_28818.md)
- [公众号 12 篇清单](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md)
- [arXiv PDF](https://arxiv.org/pdf/2609.28818)：已通读方法部分（实验与附录以略读为准）：§III KeyGen 方法（A 3D 关键点检测、B 策略学习）、§IV 基准与演示生成

## 推荐继续阅读

- [arXiv:2609.28818](https://arxiv.org/abs/2609.28818)
- [项目页](https://robo-keygen.github.io/)
