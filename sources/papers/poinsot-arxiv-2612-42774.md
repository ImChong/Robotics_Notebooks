# POINSOT: A Five-Point View of Simulation-Only Training for Humanoid Loco-Manipulation

- **类型：** paper
- **原文：** [arXiv:2612.42774v1](https://arxiv.org/abs/2612.42774v1) · [PDF](https://arxiv.org/pdf/2612.42774v1)
- **作者：** Hongming Chen、Yudong Fan、Qize Yu、Xinhang Liu、Hongxi Wang、Ziliang Li、Teli Ma、Jiangpeng Hu、Zewei Zhang、Peize Liu、Zhuoran Li、Zehui Zhao、Liang Pan、Heming Wang、Yuntao Ma、Qiming Zhang、Ping Luo、Tingxiang Fan
- **机构：** 亮源新创（Light Origins）、中山大学、北京大学、香港科技大学（广州）、香港大学、香港科技大学、哈尔滨工业大学（深圳）
- **发布日期：** 2026-12-26
- **核对范围：** 2026-12-29 取得 v1 9 页 PDF，通读正文 §I–V、公式 1–14、表 I–IV、图 1–6 图注与参考文献；无独立附录。另核对官方项目页，代码待发布。
- **通读：** 已完成
- **项目页：** https://xiaodao-chen.github.io/poinsot/
- **映射：** [POINSOT 详情](../../wiki/entities/paper-poinsot.md) · [项目页归档](../sites/poinsot.md)

## 核心摘录（归纳）

1. 29 维五点目标（骨盆位置航向 5、双掌位置与 6D 旋转各 9、双踝位置各 3）。跟踪器命令 11×(29+58)+6=963，编码为 64 维；10 帧本体观测与 latent 解码至 29 关节目标。训练使用地形条件可微世界模型和多尺度奖励，在线跟踪器不直接接收地形。对 wiki 的映射：[核心原理](../../wiki/entities/paper-poinsot.md#核心原理)。
2. 程序化关键姿态、MotionBricks、保持支撑脚和手部接触修正，仿真用特权物体位姿校正手掌、不改脚踝，再记录真实执行轨迹进行 three.js 渲染和外观随机化；π0.5 从机载图像、关节及重力微调。对 wiki 的映射：[数据与部署](../../wiki/entities/paper-poinsot.md#数据与部署)。
3. 同 657 条训练楼梯轨迹和 24 种外观、各 1 epoch，评估相同轨迹的原/改色场景 1,314 次；五点 1,300 与 latent 537 成功，反馈也不同；真机四任务 11/12、楼梯 2/3，外置里程计、人工技能切换。对 wiki 的映射：[评测与证据](../../wiki/entities/paper-poinsot.md#评测与证据)。
