# AeroDive：Skydive 零样本航空视觉语言导航（仿真）

- **类型：** paper
- **入库日期：** 2026-12-26
- **项目页：** https://github.com/Admire-ljb/AeroDive
- **代码：** https://github.com/Admire-ljb/AeroDive
- **论文：** https://arxiv.org/abs/2612.30655 · [PDF](https://arxiv.org/pdf/2612.30655)
- **核对范围：** arXiv v1 13 页 §1–5、Appendix A–E、表1–10及图1–7图注；固定提交 440526597e29c87e200a7ecdb4c1a5b918e78466 README、docs/getting-started.md、paper/cvpr/README 与 aerodive/__main__.py、travel_session.py 静态核对。未运行导航或控制命令。
- **通读：** 已完成
- **知识页：** [独立详情节点](../../wiki/entities/paper-aerodive.md)

## 原文核对与证据

Jiabin Lou、Chenxi Sang、Haobo Zhou、Yifan Chen 等，浙江大学、北京航空航天大学。报告采用同步停表 AirSim 推理与执行协议，五路 RGB 视角与动作反馈进入 Skydive，模型选择导航、下降观察或停止，评估器保存真值；没有飞行演示训练或模型微调。论文讨论连续飞行时间预算但所有报告飞行均为停表条件。

表1/8：UO首19任务皆 TropicalIsland，16目标位置，11/19=57.89% SR、50.21% SPL、13/19=68.42% oracle；全629任务 TravelUAV 基线22.42% SR和20.51% SPL不能直接比较。排除早期14个重叠ID仅2/5=40%；开发组跨五地图3/5。总1750决策，路径与成功不等价；曾进入范围但没有正确停止仍判失败，U19最终4.13 m因stall无合法停止。

代码 README、论文目录记录59行来自27个任务ID的重复版本与回放；repo 开放模拟框架和逐项CSV，但完整原始日志/深度图、模型服务和环境不随仓库交付。依赖 TravelUAV 5730117、PyRUA-Lean 80838c8，场景大约59 GiB；未见仓库 LICENSE 文件，不应默认可商用。

## 对 wiki 的映射

- [独立项目页](../../wiki/entities/paper-aerodive.md)：AeroDive 在 TravelUAV/AirSim 中将通用视觉电脑操作智能体接入模拟无人机，以语言查询和多视角反馈分析目标搜索及停止失败。
- [源码归档](../../sources/repos/paper-aerodive-2026-12-26.md)
