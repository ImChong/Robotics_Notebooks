# ContactBench 1.0（arXiv:2610.24512）

> 来源归档（paper）

- **标题：** ContactBench 1.0: A Benchmark for Everyday Contact-Rich Robotic Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.24512>
- **PDF：** <https://arxiv.org/pdf/2610.24512>
- **项目页：** <https://jingyi-xiang.github.io/contactbench/>
- **入库日期：** 2026-11-01
- **线索来源：** [模型还在思考，目标已经移动：机器人评测该把时间算进来吗？](../blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)（具身智能小站，2026-11-01）
- **一句话说明：** ContactBench 1.0用可打印物体与可调阻力仿真覆盖日常接触技能；六项实测任务中，加入触觉未带来明显提升，提示传感器与策略利用能力需分别评估。

## 开源状态

- 公开仿真与资产入口：[contactbench-sim 固定提交](https://github.com/Michaelwyx/contactbench-sim/tree/f51f6aab24ac72c8b4435643efe058c07d73c735)（MIT）。固定 README 报告 22 个有脚本的基础任务、73 条可运行配置，另有仅场景任务；不包含论文真机策略训练与评估流水线。

## 历史摘录（二手线索；原文核对见下）

- 把日常接触技能做成可复现任务。
- ContactBench 1.0用可打印物体与可调阻力仿真覆盖日常接触技能；六项实测任务中，加入触觉未带来明显提升，提示传感器与策略利用能力需分别评估。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-contactbench-1-0](../../wiki/entities/paper-contactbench-1-0.md)
- [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-01-56-papers-technology-map.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2610.24512v2>
- **核对范围：** 23 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

v2 表 III 每方法每任务 30 回合，螺母套入任务 π₀.₅ 与 FTP-1 均 14/30，但腕力超过 40 N 的回合分别 27% 与 83%。部分方法未评估某些任务，空格不是零分。

评测选取六项适用单臂平行夹爪的任务，不能从某触觉策略结果推出所有触觉配置都无用，也不宜把阈值直接沿用为安全标准。
