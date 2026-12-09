# skrl

> 来源归档（Humanoid Motion Intelligence 开源项目主表）

- **标题：** skrl
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/Toni-SM/skrl
- **入库日期：** 2026-07-30
- **一句话说明：** 以统一代理、内存、模型和训练器接口覆盖PyTorch、JAX及多种仿真环境，允许在相同任务上切换PPO、SAC等算法；模块化结构便于插入自定义网络与记录器做受控比较。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/skrl.md`](../../wiki/entities/skrl.md)

- **通读：** 已完成

- **核对范围：** 通读 Toni-SM/skrl 固定提交 819e8b1b 的 README、Runner API 文档、官方示例及 PyTorch Runner 实现

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [skrl](../../wiki/entities/skrl.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)

## skrl 的一手资料复核

- Runner 从已适配环境和配置构造模型、Memory、Agent 与 Trainer。run 依据 train 或 eval 交给 Trainer，同一入口不意味着不同后端使用相同张量类型。
- 对应条目：[skrl](../../wiki/entities/skrl.md)

## skrl 的运行入口核对

- **提交及入口：** [`Toni-SM/skrl@819e8b1b`](https://github.com/Toni-SM/skrl/tree/819e8b1bcb173bec6c9d1c742278f96ab35e033d) · [`README.md`](https://github.com/Toni-SM/skrl/blob/819e8b1bcb173bec6c9d1c742278f96ab35e033d/README.md)、[`docs/source/api/utils/runner.rst`](https://github.com/Toni-SM/skrl/blob/819e8b1bcb173bec6c9d1c742278f96ab35e033d/docs/source/api/utils/runner.rst)、[`docs/source/snippets/runner.txt`](https://github.com/Toni-SM/skrl/blob/819e8b1bcb173bec6c9d1c742278f96ab35e033d/docs/source/snippets/runner.txt)、[`skrl/utils/runner/torch/runner.py`](https://github.com/Toni-SM/skrl/blob/819e8b1bcb173bec6c9d1c742278f96ab35e033d/skrl/utils/runner/torch/runner.py)
- **核对结果：** 图覆盖 PyTorch Runner 的常规任务。环境适配和模型构造独立于 Trainer 的训练或评估模式。
- **对应条目：** [skrl](../../wiki/entities/skrl.md)
