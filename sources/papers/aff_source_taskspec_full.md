# Affordance Detection for Task-Specific Grasping Using Deep Learning / 用于任务专用抓取的深度可供性检测

> 一手资料核对，保留链接与结论，不转存出版社正文。

- **原始链接：** <https://www.cs.columbia.edu/~allen/S19/Student_Papers/kragic_affordance_grasp_planning.pdf>（PDF SHA-256：`557a690a47a4fb6fa0b07912b3e350d4103b04fa5731443c8ee0ec2860271834`）
- **通读：** 已完成
- **核对范围：** IEEE-RAS Humanoids 2017 论文全文（Columbia 教学存档的会议版）、图 1–19 与参考文献。
- **核对日期：** 2026-12-12。
- **沉淀：** [独立论文节点](../../wiki/entities/paper-aff-affordance-detection-for-task-specific-grasping-using-de.md)。

## 方法、评测与边界

- 三维卷积网络在体素化输入上估计用途、对象类别和朝向，将对象用途与其部位关联；规划器用手指接触、物体几何和任务限制筛选抓取。用途预测与抓取约束求解是不同环节。
- 第 VI 节覆盖 10 个对象类别和 5 类任务的合成点云。图 16 的可供性整体 AUC 在完整、部分点云分别为 0.8461 和 0.7792；图 17/18 的分类和姿态准确率不能当作抓取成功率。
- 测试说明未见实例来自固定的对象类别；规划展示不能当作真实机器人跨任务闭环验证。

## 可复现边界

本次未核实该论文有可审计的官方训练或部署源码。
