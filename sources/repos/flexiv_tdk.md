# flexiv_tdk

> 来源归档（国内具身开源全景）

- **标题：** flexiv_tdk
- **类型：** repo
- **机构：** 非夕科技
- **链接：** https://github.com/flexivrobotics/flexiv_tdk
- **分类：** 数据集/Benchmark
- **入库日期：** 2026-09-06
- **一句话说明：** 非夕科技 开源项目 flexiv_tdk（数据集/Benchmark），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-flexiv-tdk.md`](../../wiki/entities/cn-os-flexiv-tdk.md)

## 开源状态

- **固定提交的许可范围：** 根目录 Apache-2.0，不推定厂商预编译库的内部实现已公开。

## 对 wiki 的映射

- [wiki/entities/cn-os-flexiv-tdk.md](../../wiki/entities/cn-os-flexiv-tdk.md)

## 一手资料核对

- **固定快照：** [`772543f7`](https://github.com/flexivrobotics/flexiv_tdk/tree/772543f7678f55e8005f0559ac0d559e04d98de9)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/flexivrobotics/flexiv_tdk/blob/772543f7678f55e8005f0559ac0d559e04d98de9/README.md)
- [`example_py/transparent_cartesian_teleop_lan.py`](https://github.com/flexivrobotics/flexiv_tdk/blob/772543f7678f55e8005f0559ac0d559e04d98de9/example_py/transparent_cartesian_teleop_lan.py)
- [`LICENSE`](https://github.com/flexivrobotics/flexiv_tdk/blob/772543f7678f55e8005f0559ac0d559e04d98de9/LICENSE)

- **源码要点：** 示例区分主端与从端并处理笛卡尔运动/力反馈，具体设备控制通过厂商库完成。 入口根据序列号配对机器人，创建 TransparentCartesianTeleopLAN 并开始遥操作；控制台线程与可选脚踏数字输入线程控制 Engage，退出时停止会话。
- **验证边界：** 示例不证明公网延迟下的稳定性，也不包含可直接用于策略训练的示范数据。
