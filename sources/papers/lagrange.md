# Lagrange: Topology-Aware Compilation and Adaptive Contact-Pool Isolation for Heterogeneous GPU Robot Learning

- **类型：** paper
- **原文：** [arXiv:2612.33284v1](https://arxiv.org/abs/2612.33284v1) · [PDF](https://arxiv.org/pdf/2612.33284v1) · [HTML](https://arxiv.org/html/2612.33284v1)
- **版本：** v1，2026-12-20，cs.RO 预印本
- **核对范围：** v1 全文第 I–V 节、算法 1、图 1–4、表 I–V 和参考文献。
- **通读：** 已完成
- **作者（原文顺序与机构编号）：** Fangcheng Jin¹、Yuqi Wang³、Xiaoze Yuan³、Guodong Yang¹²、Zhengtao Zhang¹、En Li¹²、Xinran Yu²、Hongzheng Sun¹、Xiaolong Hui³、Tianbo Yang¹、Boqian Liu⁴。
- **机构：** ¹ 中国科学院自动化研究所；² 中国科学院大学人工智能学院；³ 北京中科慧灵机器人技术有限公司；⁴ 北京理工大学。
- **机构名称核对：** 机构编号据 v1 首页，③ 中文全称据 [CASBOT 官方介绍](https://www.hlrobot.tech/about)。
- **代码：** [官方仓库及复现入口](../repos/lagrange.md)

## 原文要点

- **第 II 节、第 III-A 节、算法 1：** 按场景拓扑分桶，以物理兼容性为约束，将闲置自由度成本、每桶启动开销和凸碰撞暂存区计入搜索，在显存预算内选择候选分区。
  - 对 wiki 的映射：[核心原理](../../wiki/entities/paper-lagrange.md#核心原理)。
- **第 III-B/C 节、图 1 与图 3：** 静态分桶隔离接触池，动态探测初始化容量，训练中在采样批次边界按跨步峰值和溢出扩容。四状态优势估计阻断故障向前序优势传播，但高接触样本仍可能被选择性丢掉。
  - 对 wiki 的映射：[流程总览](../../wiki/entities/paper-lagrange.md#流程总览)。
- **第 IV–V 节、表 I–V：** 主实验是单张 RTX 5880 Ada；Franka 同引擎消融、G1 跨显卡容量探测与独立 CPU MuJoCo 评测回答不同问题。自动编译针对单一机器人本体，跨本体演示采用人工分桶。
  - 对 wiki 的映射：[实验与评测](../../wiki/entities/paper-lagrange.md#实验与评测)。
