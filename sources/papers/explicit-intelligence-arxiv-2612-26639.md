# Explicit Intelligence · 论文原文归档

- **论文：** [arXiv:2612.26639v1](https://arxiv.org/abs/2612.26639v1) · [HTML 全文](https://arxiv.org/html/2612.26639v1) · [PDF](https://arxiv.org/pdf/2612.26639v1)
- **作者：** Jianfei Guo、Yufeng Jin、Weiran Liao、Qian Wang、Anrui Wang、Xiaogang Jia（Chaser Robotics）
- **版本：** 2026-12-16，v1 预印本。
- **核对范围：** arXiv HTML v1 正文第 I–VII 节、算法 1、图 1–10 图注、实验口径、局限与参考资料条目；未列独立附录。
- **通读：** 已完成
- **官方技术说明：** [Chaser Robotics 项目归档](../sites/chaser-explicit-intelligence.md)
- **对 wiki 的映射：** [显式智能](../../wiki/entities/paper-explicit-intelligence.md)

## 原文要点

1. 第 II–III 节：嵌套状态图使用节点契约约束输入、进入条件、不变量和结果；物理孪生从回放真机关节与比对真机遥测中校正，而非单靠图像相似。
2. 第 IV 节、算法 1：预先准备求解知识，不储存固定轨迹。部署时由场景几何和目标重新求轨迹；目标域之外可拒绝。
3. 第 V 节：货架是真机，厨房端到端是孪生；新货架与替换夹爪的迁移评估也在孪生。第 VII 节未验证学习型技能，任意柔性物体和精细操作仍受状态估计限制。
