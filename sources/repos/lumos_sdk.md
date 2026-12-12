# lumos_sdk

> 来源归档（国内具身开源全景）

- **标题：** lumos_sdk
- **类型：** repo
- **机构：** 鹿明机器人
- **链接：** https://github.com/LumosRobot/lumos_sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 鹿明机器人 开源项目 lumos_sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-lumos-sdk.md`](../../wiki/entities/cn-os-lumos-sdk.md)

## 开源状态

- **固定提交的许可范围：** 固定快照根目录未找到许可，不以公开可见推断再分发许可。

## 对 wiki 的映射

- [wiki/entities/cn-os-lumos-sdk.md](../../wiki/entities/cn-os-lumos-sdk.md)

## 一手资料核对

- **固定快照：** [`43c2a801`](https://github.com/LumosRobot/lumos_sdk/tree/43c2a801876ef40548689abc14d980d081cbde9a)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/LumosRobot/lumos_sdk/blob/43c2a801876ef40548689abc14d980d081cbde9a/README.md)
- [`src/sdk_robot_manager.cpp`](https://github.com/LumosRobot/lumos_sdk/blob/43c2a801876ef40548689abc14d980d081cbde9a/src/sdk_robot_manager.cpp)
- [`example/nix_joint_cmd.cpp`](https://github.com/LumosRobot/lumos_sdk/blob/43c2a801876ef40548689abc14d980d081cbde9a/example/nix_joint_cmd.cpp)
- [`python/nix_robot_state.py`](https://github.com/LumosRobot/lumos_sdk/blob/43c2a801876ef40548689abc14d980d081cbde9a/python/nix_robot_state.py)

- **源码要点：** 开发端构建 LCM 客户端并订阅状态，状态消息经解码供命令行观察；等待过程独立判断目标状态及超时。
- **验证边界：** 未验证状态切换抖动、模型表现或实时保证；公开仓库内容不可自动视为允许复制分发。
