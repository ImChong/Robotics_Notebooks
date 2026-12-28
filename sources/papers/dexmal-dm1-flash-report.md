# DM1-Flash: Towards Dexterous Intelligence

- **类型：** 技术报告。
- **作者：** Dexmal Team（作者名单见 p.28）。
- **原文：** https://dexmal.github.io/opendm/paper/DM1-Flash-Towards-Dexterous-Intelligence.pdf
- **发布：** 2026-12-28。
- **核对范围：** 官方 PDF 29 页（20,614,730 bytes），正文 §§1–7、公式1–7、表1–8、图及图注、作者名单、参考文献，无独立附录。
- **通读：** 已完成
- **映射：** [DM1-Flash](../../wiki/entities/dexmal-dm1-flash.md)。

课题将示范推理与动作窗对齐，TCP 表示每个动作块共同锚定最新位姿。在线阶段 1564 仿真任务专家纠正加离线 CFM 监督，不是 RL。§6 给出真实 178 任务 534 次 trial、成功 336/534；64.25秒只算成功回合，24.86成功/小时计失败；无思维链54.87%。跨机型 8×78 任务，异构组合 23.08% SR、49.49%平均进展。公开四基准零样本，LocoManiLab 两个 SFT 策略为仿真，非真机。§5.2 CUDA重放速度与真实闭环控制频率不同。
