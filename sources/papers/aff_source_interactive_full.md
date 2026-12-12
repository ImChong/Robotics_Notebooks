# Training Agents With Interactive Reinforcement Learning and Contextual Affordances / 结合互动强化学习与语境可供性训练智能体

> 一手资料核对，保留链接与结论，不转存出版社正文。

- **原始链接：** <https://www2.informatik.uni-hamburg.de/wtm/publications/2016/CMWW16/Cruz_tcds_2016.pdf>（PDF SHA-256：`546cc858d85b8c097665dc757f795ea9161fd94efeb619e73c1498979e06577d`）
- **通读：** 已完成
- **核对范围：** IEEE TCDS 2016 全文（汉堡大学作者实验室存档）、图 1–17 与表 I–III。
- **核对日期：** 2026-12-12。
- **沉淀：** [独立论文节点](../../wiki/entities/paper-aff-training-agents-with-interactive-reinforcement-learning.md)。

## 方法、评测与边界

- 论文把桌面清洁抽象为离散状态和动作。语境可供性模型用当前状态、待执行动作和物体预测效果，对可能导致失败的动作提前干预；交互强化学习试验另让已有经验的老师给第二个智能体动作建议，调节反馈概率与建议准确性。
- 图 13–17 对比普通 RL、带语境可供性的 RL 和有老师建议的条件；讨论里普通 RL 加每步小惩罚后的 35% 属于模拟学习曲线，与文中前序工作的 4% 对比，不是仿真到真机的测试点。
- 模拟桌面有限状态任务，不是用真实人类示教数据训练通用策略；文中老师建议结果不能直接外推到现实操作。

## 可复现边界

本次未核实该论文有可审计的官方训练或部署源码。
