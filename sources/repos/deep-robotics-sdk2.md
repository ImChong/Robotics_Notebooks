# deep-robotics-sdk2

> 来源归档（国内具身开源全景）

- **标题：** deep-robotics-sdk2
- **类型：** repo
- **机构：** 云深处科技
- **链接：** https://github.com/DeepRoboticsLab/deep-robotics-sdk2
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 云深处科技 开源项目 deep-robotics-sdk2（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-deep-robotics-sdk2.md`](../../wiki/entities/cn-os-deep-robotics-sdk2.md)

## 开源状态

- **固定提交的许可范围：** 根目录 BSD 3-Clause，模型及外部依赖的条款另查。

## 对 wiki 的映射

- [wiki/entities/cn-os-deep-robotics-sdk2.md](../../wiki/entities/cn-os-deep-robotics-sdk2.md)

## 一手资料核对

- **固定快照：** [`c8925238`](https://github.com/DeepRoboticsLab/deep-robotics-sdk2/tree/c8925238614e785fa95483b49b5c4818004af85e)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/DeepRoboticsLab/deep-robotics-sdk2/blob/c8925238614e785fa95483b49b5c4818004af85e/README.md)
- [`src/dr02_pro/docs/STATE_MACHINE.md`](https://github.com/DeepRoboticsLab/deep-robotics-sdk2/blob/c8925238614e785fa95483b49b5c4818004af85e/src/dr02_pro/docs/STATE_MACHINE.md)
- [`src/dr02_pro/state_machine/main.cpp`](https://github.com/DeepRoboticsLab/deep-robotics-sdk2/blob/c8925238614e785fa95483b49b5c4818004af85e/src/dr02_pro/state_machine/main.cpp)
- [`src/dr02_pro/state_machine/humanoid_state_machine.hpp`](https://github.com/DeepRoboticsLab/deep-robotics-sdk2/blob/c8925238614e785fa95483b49b5c4818004af85e/src/dr02_pro/state_machine/humanoid_state_machine.hpp)
- [`LICENSE`](https://github.com/DeepRoboticsLab/deep-robotics-sdk2/blob/c8925238614e785fa95483b49b5c4818004af85e/LICENSE)

- **源码要点：** DR02 Pro 示例通过入口创建状态机；运行状态和策略适配由各自接口组织。 可执行入口以 DR2PRO 实例运行 Start、Run、Stop。状态机源码设置 2 ms 循环计时器；这是目标周期，不是实测抖动。
- **验证边界：** 本次静态核对并未在 DR02 Pro 上执行，也不以样例状态机推断所有平台行为。
