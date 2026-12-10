# papers0314/AutoStageRL

- **类型：** 论文作者公开的实验源码与仿真资产。
- **仓库：** [GitHub](https://github.com/papers0314/AutoStageRL) · [核查快照 5d28438](https://github.com/papers0314/AutoStageRL/tree/5d28438aef2d74852a1e695a88a9098ae252361f)。
- **论文：** [arXiv 2612.06980v1](https://arxiv.org/abs/2612.06980v1) · [原文档案](../papers/autostagerl_arxiv_2612_06980.md)。
- **核查日期：** 2026-12-10。公开代码不等于开源许可；快照的根目录未见 LICENSE。训练、仿真、硬件与模型 API 未在本次入库执行。

## 入口与产物

- 根目录 [README](https://github.com/papers0314/AutoStageRL/blob/5d28438aef2d74852a1e695a88a9098ae252361f/README.md) 的主实验以 `eureka.py` 开始：Hydra robot–task 配置与 `H2Q_EMBODIMENT` 要匹配。重新生成计划和奖励需要 Replicate 的模型访问；个别奖励模块会被实际执行，复用时应先审签并隔离运行。
- 已核对 `eureka.py`、`auto_stages.py`、`validation.py`、`micro_iter.py`、`train_full.py`、`task-level/train_multistate.py`、`record_showcase.py` 和环境奖励链入口。根目录提供重训与奖励门控回归入口；画图脚本所需完整训练日志未随仓发布。
- Git 树核对到 3 个演示视频、27 份运行状态索引、9 套 `release/` 中的首轮发布材料；包含阶段计划、奖励、参数、checkpoint 与评测视频。B1Z1 抓取举升发布示例是 36/48，而不是论文的三轮均值。G1 搬运与放置发布入口显式带两个 checkpoint，不能只加载最终放置策略。

## 对 wiki 的映射

- [论文与源码时序](../../wiki/entities/paper-autostagerl.md)
