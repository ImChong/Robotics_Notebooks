# meituan-longcat/EmbodiGrade

- **机构：** 美团 LongCat / 北京航空航天大学
- **仓库：** <https://github.com/meituan-longcat/EmbodiGrade>
- **主页：** <https://meituan-longcat.github.io/EmbodiGrade/>
- **数据：** [Hugging Face 数据目录](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/tree/2b61a2ceaa6ed9a09a224a7d03f44d60d5c1088a)；公开、非 gated 的仓库元数据已核对，未下载完整资产。
- **核对范围：** 主 README 的任务、部署、下载、评测与榜单协议；两分支的官方训练/部署文档与核心调用路径。通过公开 Git 读取报告和源码；未启动模型或仿真。
- **通读：** 已完成
- **许可证：** 主仓根 LICENSE 为 MIT。数据、第三方资产与模型依各自条款，不套用根许可。
- **核对日期：** 2026-12-21 首次；2026-12-25 更新。

## 2026-12-25 版本复核

- master 当前 [0657fa3f30f89c3be456ce950bfc72fd75c86385](https://github.com/meituan-longcat/EmbodiGrade/tree/0657fa3f30f89c3be456ce950bfc72fd75c86385)，2026-12-24 10:52 UTC。GitHub compare 从下述旧提交起2次提交，仅 README.md 与 CITATION.cff 变化，包含正式 arXiv 链接和榜单入口。
- few-shot 当前 [64f0cd0d83eae7ab7fc8885ed287159457f75055](https://github.com/meituan-longcat/EmbodiGrade/tree/64f0cd0d83eae7ab7fc8885ed287159457f75055)，2026-12-24 10:52 UTC；与旧 07c2d9c9 无共同祖先（compare 404），但两棵递归树均2711项、未截断，按路径逐 blob 比较，仅 README.md 与 CITATION.cff 变化。核心训练、仿真运行和评分代码 blob 不变；两个最新分支 README 同一 blob `95ce4599ff4ec7149e2cfb8b884edd1317ff390f`。版本名称 Release 1.0 不等于新的策略或评测协议。
- 最新 README、few-shot 的 policy/README.md 和 eval/README.md 复核：110/160 零样本、578 少样本、ICL Coming Soon；零样本独立安全评分代码亦 Coming Soon，不能据论文描述宣称代码可运行安全评分。11套策略的训练/serve入口需自备对应权重和归一化。旧版本与公开源码读取结论继续有效。
- HF revision 仍为此前的 `2b61a2ceaa6ed9a09a224a7d03f44d60d5c1088a`；实际 split metadata 和任务目录数量详见[数据归档](../datasets/embodigrade.md)。

| 路径 | 固定版本和入口（首次核查，核心源码与最新版本一致） |
| --- | --- |
| 零样本 | [`master @ f1f3e6e4`](https://github.com/meituan-longcat/EmbodiGrade/tree/f1f3e6e42b5c0063a9f69abb9dd43494dfea1e44)；[`python -m tools.eval` 指南](https://github.com/meituan-longcat/EmbodiGrade/blob/f1f3e6e42b5c0063a9f69abb9dd43494dfea1e44/tools/eval/README.md)、[`worker.py`](https://github.com/meituan-longcat/EmbodiGrade/blob/f1f3e6e42b5c0063a9f69abb9dd43494dfea1e44/tools/eval/run/worker.py)、[`sim/utils/tools.py`](https://github.com/meituan-longcat/EmbodiGrade/blob/f1f3e6e42b5c0063a9f69abb9dd43494dfea1e44/sim/utils/tools.py)。Newton，Python 3.12，Linux x86-64，CUDA 13 兼容 NVIDIA 驱动。 |
| 少样本 | [`few-shot @ 07c2d9c9`](https://github.com/meituan-longcat/EmbodiGrade/tree/07c2d9c9cd68c30ba7d435c1026db53dcf7098ca)；[训练与转换](https://github.com/meituan-longcat/EmbodiGrade/blob/07c2d9c9cd68c30ba7d435c1026db53dcf7098ca/policy/README.md)、[部署/评测](https://github.com/meituan-longcat/EmbodiGrade/blob/07c2d9c9cd68c30ba7d435c1026db53dcf7098ca/eval/README.md)、[`open_loop.py`](https://github.com/meituan-longcat/EmbodiGrade/blob/07c2d9c9cd68c30ba7d435c1026db53dcf7098ca/eval/evaluation/open_loop.py)。闭环文档要求 NVIDIA RTX / PhysX；模型和对应归一化文件按策略准备。 |
| 数据目录 | 发布版 README 列零样本任务、少样本示范与仿真资产三类下载，约 23.62 / 78.48 / 7.75 GB（标示值）；不应默认全量拉取。 |

- 论文里规划 160 个零样本任务；当前 `master` 发布 110 个，移动操作 50 个和 ICL 未发布。不要把项目页的总设计数写成可下载任务数。
- 少样本文档明确不分发模型权重。归一化、原始训练与评测分组和历史 checkpoint 必须匹配，才能比较参考数字。
- 对照：[报告归档](../papers/embodigrade-official-report.md) · [知识节点](../../wiki/entities/paper-embodigrade.md)
