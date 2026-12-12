# HiLo-WAM 官方仓库

> 来源归档（repo）

- **标题：** HiLo-WAM: Decoupling Long-Horizon Task Evolution and Local Dynamics in World Action Models
- **类型：** repo
- **链接：** https://github.com/xywang227/HiLo-WAM
- **arXiv：** <https://arxiv.org/abs/2611.05023>
- **入库日期：** 2026-11-05
- **一句话说明：** HiLo-WAM 用稀疏画面跟踪任务进度，用密集画面观察眼前的手物接触，两路信息共同引导动作。
- **沉淀到 wiki：** [`wiki/entities/paper-hilo-wam.md`](../../wiki/entities/paper-hilo-wam.md)

## 开源状态

- **已开源**：仓库可达（git ls-remote）。 仓库内容以 README 与 release 为准（本次仅用 `git ls-remote` 核实可达，未逐个阅读 README）。

## 固定源码复核

- [`7025bcc5` 入口](https://github.com/xywang227/HiLo-WAM/blob/7025bcc56b8df90a2be21ff58e33709e1600bbae/experiments/robotwin/hilo_wam_policy/deploy_policy.py)：仿真单任务入口 eval_robotwin_single.py 在配置检查后启动 RoboTwin 的 script/eval_policy.py；时序图对齐其中的 HiLo-WAM policy 适配器，不是 GR-3 真机脚本。
- 按稳定提交静态读代码；未安装依赖、加载检查点或运行仿真/真机。
