# SO-101 Bench 官方仓库

> 来源归档（repo）

- **标题：** SO-101 Bench: Accessible Spatial Manipulation
- **类型：** repo
- **链接：** https://github.com/5hadytru/so101_bench
- **arXiv：** <https://arxiv.org/abs/2610.36420>
- **入库日期：** 2026-10-28
- **一句话说明：** 为 SO-101 建立数字孪生与语言条件空间操作基准，区分见过对象、未见实例和未见类别。
- **沉淀到 wiki：** [`wiki/entities/paper-so-101-bench.md`](../../wiki/entities/paper-so-101-bench.md)

## 开源状态

- **已开源**：仓库可达（git ls-remote）。项目页 HTTP 200。 仓库内容以 README 与 release 为准（本次仅用 `git ls-remote` 核实可达，未逐个阅读 README）。

## 一手源码复核

- **固定版本：** [470e09e2b66658049e1248378f20ce39bd134ad6](https://github.com/5hadytru/so101_bench/tree/470e09e2b66658049e1248378f20ce39bd134ad6)。
- **核对范围：** README 安装/模型服务/评测/许可，`scripts/groot_eval.py` 仿真回合、`scripts/score_eval.py` 日志与宏平均、`tasks/val_set.jsonl` 与 `tasks/mmrv_eval.jsonl`。
- **通读：** 已完成

可下载的验证集 135 回合，配对布局文件 45 回合；排行榜的完整 916 回合含保留资产，不是同一个集合。代码 Apache-2.0，Isaac Lab 派生模板保留 BSD-3-Clause 文件头，第三方资产与权重按各自卡片。本次以 135 全成功的**合成日志**跑作者 scorer，确认覆盖 15/15 单元，得分 100.0；此结果只是计分器检查，未运行模拟器、策略或真机。
