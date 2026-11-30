# Escaping the Instruction Black Hole of Vision-Language-Action Policies via Optimal-Transport Wormholes

- **版本：** arXiv:2611.34280v1；提交时间 11 月 25 日（arXiv UTC 日期）
- **作者／机构：** Xuetao Li 等；武汉大学、Style3D Research、长安汽车相关实验室
- **核对日期：** 2026-11-30
- **核对范围：** 官方 PDF 理论、实证、讨论、Methods 与补充消融；静态核验官方客户端的切换分支；官方仓库含 LIBERO 客户端、openpi 策略服务器、入口构建和运行脚本；仅静态核对，未运行策略。
- **通读：** 已完成

- [原文入口](https://arxiv.org/abs/2611.34280v1) · [PDF](https://arxiv.org/pdf/2611.34280v1) · [HTML](https://arxiv.org/html/2611.34280v1)
- [作者提供的入口](https://github.com/xtli12/WarmHole)
- [公开实现](https://github.com/xtli12/WarmHole)

## 原文定位

- **研究问题：** 固定示范中承诺之后状态足以识别原任务，监督并不能迫使模型继续读新的指令。
- **方法链路：** 中途收到新指令 → 采样旧任务延续与新任务入口库 → Sinkhorn 匹配入口 → 限速抬升与转移 → 冻结策略接手。
- **证据口径：** 指定 LIBERO-Spatial 任务对，承诺后默认 π₀ 0%、π₀.₅ 1.2%，Wormhole 两者均为 93.1%（每行 160 次，95% CI 88.1–96.1，无旧目标捕获）。AW 蒸馏是另一实验，其 92.1% 不应混入。该场景移除 OT 并未改变被选入口，未证明 OT 本身的增益。
- **复现边界：** 需要同工作空间绝对位姿入口和上方无障碍通道；仿真晚切换隐式释放持物，真机要显式规划安放或释放。两种基座同属一个模型族，不代表开放任务泛化。
