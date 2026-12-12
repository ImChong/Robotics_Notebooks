# mc_rtc

> 官方仓库核对；早期 HMI 策展条目保留为检索线索。

- **标题：** mc_rtc
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/jrl-umi3218/mc_rtc
- **入库日期：** 2026-07-30
- **一句话说明：** 有限状态机负责行为切换，任务栈和接触管理在实时循环内共同求解姿态、行走与操作目标。日志、GUI和机器人模块把学习策略接入WBC时的命令、约束和失败位置完整暴露出来。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/mc-rtc.md`](../../wiki/entities/mc-rtc.md)

- **一手来源：** [jrl-umi3218/mc_rtc 固定版本](https://github.com/jrl-umi3218/mc_rtc/tree/74942d467e4bb7dc294d7c8ae77244e8a2511ad6)。
- **通读：** 已完成
- **核对范围：** 所列 README、许可和与页面时序直接相关的代码路径，未对整个仓库或依赖做审计。BSD-2-Clause；限定框架自带 ticker、控制切换及 FSM 子类的周期，未核对所有驱动/插件。
- **核对路径：** [README.md](https://github.com/jrl-umi3218/mc_rtc/blob/74942d467e4bb7dc294d7c8ae77244e8a2511ad6/README.md)、[LICENSE](https://github.com/jrl-umi3218/mc_rtc/blob/74942d467e4bb7dc294d7c8ae77244e8a2511ad6/LICENSE)、[utils/mc_rtc_ticker.cpp](https://github.com/jrl-umi3218/mc_rtc/blob/74942d467e4bb7dc294d7c8ae77244e8a2511ad6/utils/mc_rtc_ticker.cpp)、[src/mc_control/Ticker.cpp](https://github.com/jrl-umi3218/mc_rtc/blob/74942d467e4bb7dc294d7c8ae77244e8a2511ad6/src/mc_control/Ticker.cpp)、[src/mc_control/mc_global_controller.cpp](https://github.com/jrl-umi3218/mc_rtc/blob/74942d467e4bb7dc294d7c8ae77244e8a2511ad6/src/mc_control/mc_global_controller.cpp)、[src/mc_control/fsm/Controller.cpp](https://github.com/jrl-umi3218/mc_rtc/blob/74942d467e4bb7dc294d7c8ae77244e8a2511ad6/src/mc_control/fsm/Controller.cpp)、[src/mc_control/fsm/Executor.cpp](https://github.com/jrl-umi3218/mc_rtc/blob/74942d467e4bb7dc294d7c8ae77244e8a2511ad6/src/mc_control/fsm/Executor.cpp)、[src/mc_control/MCController.cpp](https://github.com/jrl-umi3218/mc_rtc/blob/74942d467e4bb7dc294d7c8ae77244e8a2511ad6/src/mc_control/MCController.cpp)。
- **验证边界：** 仅静态检查；未运行外部程序、基准或机器。

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [mc_rtc](../../wiki/entities/mc-rtc.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)
