# CALVIN

> 来源归档（Humanoid Motion Intelligence 开源项目主表）

- **标题：** CALVIN
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/mees/calvin
- **入库日期：** 2026-07-30
- **通读：** 已完成
- **核对范围：** 2026-11-21 核对 arXiv:2112.03227v4 PDF 全文及 `mees/calvin@fa03f01` `README.md`、`calvin_agent/training.py`、`mcil.py`
- **一句话说明：** 把语言指令、视觉观测和连续控制组织成长时序任务链，评测策略在无需每步重置时连续完成多个目标的能力；其数据与协议重点暴露错误累积和子任务切换，而非单步抓取成功率。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/calvin-benchmark.md`](../../wiki/entities/calvin-benchmark.md)

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [CALVIN](../../wiki/entities/calvin-benchmark.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)

## 2026-12-25 源码复核

- 仓库当前浅克隆 commit `fa03f01f19c65920e18cf37398a9ce859274af76`；README MIT，读取 `calvin_models/calvin_agent/evaluation/evaluate_policy.py` 与 `datasets/base_dataset.py`。
- `evaluate_policy` 取 1000 链；`evaluate_sequence` 每链一次环境 reset，子任务 `rollout` 每次 model.reset、最多 360 步，用任务 oracle 判成功；失败停止链。相对动作 padding 将非末维设零、夹爪末维重复，绝对动作重复末帧。未运行。
