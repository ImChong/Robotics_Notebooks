# Hydra

> 官方仓库核对；早期 HMI 策展条目保留为检索线索。

- **标题：** Hydra
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/facebookresearch/hydra
- **入库日期：** 2026-07-30
- **一句话说明：** 通过分层配置组合、命令行覆盖和多运行扫描管理训练实验，可将机器人、任务、奖励与算法配置拆开复用；启动器插件还能把同一实验提交到本机、集群或调度系统。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/hydra-config.md`](../../wiki/entities/hydra-config.md)

- **一手来源：** [hydra-ecosystem/hydra 固定版本](https://github.com/hydra-ecosystem/hydra/tree/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4)。
- **通读：** 已完成
- **核对范围：** 所列 README、许可和与页面时序直接相关的代码路径，未对整个仓库或依赖做审计。MIT。分别对照单跑和默认 BasicSweeper/BasicLauncher；源码快照不是锁定的稳定发行包。
- **核对路径：** [README.md](https://github.com/hydra-ecosystem/hydra/blob/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4/README.md)、[LICENSE](https://github.com/hydra-ecosystem/hydra/blob/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4/LICENSE)、[hydra/main.py](https://github.com/hydra-ecosystem/hydra/blob/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4/hydra/main.py)、[hydra/_internal/utils.py](https://github.com/hydra-ecosystem/hydra/blob/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4/hydra/_internal/utils.py)、[hydra/_internal/hydra.py](https://github.com/hydra-ecosystem/hydra/blob/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4/hydra/_internal/hydra.py)、[hydra/_internal/core_plugins/basic_sweeper.py](https://github.com/hydra-ecosystem/hydra/blob/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4/hydra/_internal/core_plugins/basic_sweeper.py)、[hydra/_internal/core_plugins/basic_launcher.py](https://github.com/hydra-ecosystem/hydra/blob/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4/hydra/_internal/core_plugins/basic_launcher.py)、[hydra/core/utils.py](https://github.com/hydra-ecosystem/hydra/blob/6886cc2ee9d7a40bed4a1d5959a3f97fa58f71c4/hydra/core/utils.py)。
- **验证边界：** 仅静态检查；未运行外部程序、基准或机器。

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [Hydra](../../wiki/entities/hydra-config.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)
