# genisom_L1_sdk

> 来源归档（国内具身开源全景）

- **标题：** genisom_L1_sdk
- **类型：** repo
- **机构：** 智身科技
- **链接：** https://github.com/zsibot/genisom_L1_sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 智身科技 开源项目 genisom_L1_sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-genisom-l1-sdk.md`](../../wiki/entities/cn-os-genisom-l1-sdk.md)

## 开源状态

- **固定提交的许可范围：** 根目录 MIT，机器人固件不在本次核对范围。

## 对 wiki 的映射

- [wiki/entities/cn-os-genisom-l1-sdk.md](../../wiki/entities/cn-os-genisom-l1-sdk.md)

## 一手资料核对

- **固定快照：** [`f7ccbf39`](https://github.com/zsibot/genisom_L1_sdk/tree/f7ccbf393e96f1205af8cce8070c5886f9641428)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/zsibot/genisom_L1_sdk/blob/f7ccbf393e96f1205af8cce8070c5886f9641428/README.md)
- [`example/sdk_control.cpp`](https://github.com/zsibot/genisom_L1_sdk/blob/f7ccbf393e96f1205af8cce8070c5886f9641428/example/sdk_control.cpp)
- [`include/zsibot_sdk/zsibot_api.h`](https://github.com/zsibot/genisom_L1_sdk/blob/f7ccbf393e96f1205af8cce8070c5886f9641428/include/zsibot_sdk/zsibot_api.h)
- [`docs/protocol/protocol.md`](https://github.com/zsibot/genisom_L1_sdk/blob/f7ccbf393e96f1205af8cce8070c5886f9641428/docs/protocol/protocol.md)
- [`LICENSE`](https://github.com/zsibot/genisom_L1_sdk/blob/f7ccbf393e96f1205af8cce8070c5886f9641428/LICENSE)

- **源码要点：** sdk_control.cpp 创建 ROLE_SDK 的 ZsibotExecutor，读取终端输入并通过公开方法组织命令；协议文档区分遥控与 SDK 角色。
- **验证边界：** 一份键盘例程不证明轮足与纯足硬件支持同一动作、不证明运动性能或控制器内部实现。
