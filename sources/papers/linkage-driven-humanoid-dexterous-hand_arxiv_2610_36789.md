# 连杆驱动人形灵巧手（arXiv:2610.36789）

> 来源归档（paper）

- **标题：** A Fully Articulated Humanoid Dexterous Hand with Human-Level Joint Structure Enabled by Linkage-Based Actuation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.36789>
- **PDF：** <https://arxiv.org/pdf/2610.36789>
- **作者：** Li, Jihao, Wang, Jianguo, Guo, Haotian, Wang, Yanzhe, Lu, Guodong, Dong, Huixu
- **arXiv 评论栏：** （无）

- **入库日期：** 2026-11-02
- **一句话说明：** 基于连杆驱动的全关节人形灵巧手。

## 开源状态

- arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.26-10.30前沿论文动态】人形／四足33篇](../blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md)
2. **周报所述问题：** 现有灵巧手难以同时实现类人关节结构、高负载、机械可靠性和简单可控性。
3. **周报所述创新点：** Torch-Hand 采用全连杆传动，具有 21 自由度，其中拇指具有五自由度和多轴腕掌关节；所有执行器位于手掌内，并通过机械解耦减少非目标关节联动。
4. **arXiv 摘要（英文节选）：** Humanoid dexterous hands are a core component of embodied intelligence, enabling robots to translate high-level intent into rich and adaptive physical interaction. However, existing designs remain constrained by a persistent trade-off among anthropomorphic kinematic complexity, mechanical robustness, load capacity and control simplicity, limiting dexterous manipulation in unstructured environments. Here we present Torch-Hand, a fully articulated humanoid dexterous hand that replicates the joint structure and motion hierarchy of the human hand with 21 degrees of freedom (DOF), comprising a highly articulated five-DOF thumb and four DOF in each of the remaining fingers.

**对 wiki 的映射**

- [paper-linkage-driven-humanoid-dexterous-hand](../../wiki/entities/paper-linkage-driven-humanoid-dexterous-hand.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2610.36789v1>
- **核对范围：** 40 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

手能复现 33 类抓型；抓力球测的是带防滑止挡的五指压缩峰值，另有特定哑铃手柄 40 kg 的负载展示，两者不是可互换的指标。

40 kg 是特定物体和抓型的演示，不是所有动作的额定动态负载。任务回放也不等于自主识别、规划和操控均已验证。
