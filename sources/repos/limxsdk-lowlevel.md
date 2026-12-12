# limxsdk-lowlevel

> 来源归档（国内具身开源全景）

- **标题：** limxsdk-lowlevel
- **类型：** repo
- **机构：** 逐际动力
- **链接：** https://github.com/limxdynamics/limxsdk-lowlevel
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 逐际动力 开源项目 limxsdk-lowlevel（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-limxsdk-lowlevel.md`](../../wiki/entities/cn-os-limxsdk-lowlevel.md)

## 开源状态

- **许可：** 根目录 Apache-2.0，固件、SDK 二进制和模型依赖各自核许可范围。

## 对 wiki 的映射

- [wiki/entities/cn-os-limxsdk-lowlevel.md](../../wiki/entities/cn-os-limxsdk-lowlevel.md)

## 一手资料核对

- **固定源码：** [`077022c2`](https://github.com/limxdynamics/limxsdk-lowlevel/tree/077022c29ed1f3f861d7df5d95b9ccc9cce5994a)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/limxdynamics/limxsdk-lowlevel/blob/077022c29ed1f3f861d7df5d95b9ccc9cce5994a/README.md)
- [examples/test_main.cpp](https://github.com/limxdynamics/limxsdk-lowlevel/blob/077022c29ed1f3f861d7df5d95b9ccc9cce5994a/examples/test_main.cpp)
- [examples/test_humanoid.cpp](https://github.com/limxdynamics/limxsdk-lowlevel/blob/077022c29ed1f3f861d7df5d95b9ccc9cce5994a/examples/test_humanoid.cpp)
- [LICENSE](https://github.com/limxdynamics/limxsdk-lowlevel/blob/077022c29ed1f3f861d7df5d95b9ccc9cce5994a/LICENSE)

**实现证据：** 公开人形测试通过 `init` 接入后，分别注册机器人状态、IMU、遥控和诊断回调；写入命令是另一调用，不在读取状态时自动发生。

**许可：** 根目录 Apache-2.0，固件、SDK 二进制和模型依赖各自核许可范围。

**复现边界：** 公开 API、测试和二进制入口不是机器人内部控制器源码；静态排查也不能保证控制延迟或机身稳定性。
