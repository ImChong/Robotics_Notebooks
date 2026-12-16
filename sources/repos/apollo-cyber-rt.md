# Apollo Cyber RT 官方文档与源码归档

- **机构：** 百度 Apollo（Baidu Apollo）
- **官网：** [Apollo Cyber RT](https://developer.apollo.auto/cyber.html)
- **代码：** [ApolloAuto/apollo / cyber](https://github.com/ApolloAuto/apollo/tree/89a633d4817b8c3e2cea6c9ff3a4daefd9d9ae99/cyber)
- **版本：** Apollo `v11.0.0`，提交 `89a633d4817b8c3e2cea6c9ff3a4daefd9d9ae99`，Apache-2.0。
- **核对范围：** 官方 Cyber RT README、术语、快速开始、开发者 API 的通信/组件/Launch/录制章节和开发者工具的监控/录放章节；对照 v11.0.0 的 mainboard、双输入组件示例、Component、DataVisitor、AllLatest、HybridTransmitter、传输配置与调度器工厂；不含全栈业务源码和实车验证。
- **通读：** 已完成

## 一手入口

| 资料 | 用途 |
| --- | --- |
| [Quick Start](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/doxy-docs/source/CyberRT_Quick_Start.md) | 示例组件、构建及启动 |
| [API for Developers](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/doxy-docs/source/CyberRT_API_for_Developers.md) | Node、Reader/Writer、Service/Client、Component、DAG、Launch |
| [Developer Tools](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/doxy-docs/source/CyberRT_Developer_Tools.md) | Channel 监控、记录和回放 |
| [源码：mainboard](https://github.com/ApolloAuto/apollo/tree/v11.0.0/cyber/mainboard) / [双输入示例](https://github.com/ApolloAuto/apollo/tree/v11.0.0/cyber/examples/common_component_example) | 核对动态装载和实际 Proc 签名 |
| [源码：DataVisitor](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/data/data_visitor.h) / [AllLatest](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/data/fusion/all_latest.h) | 核对主消息触发配最新副消息，不做时间戳匹配 |
| [源码：transport_conf.proto](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/proto/transport_conf.proto) / [HybridTransmitter](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/transport/transmitter/hybrid_transmitter.h) | 核对默认传输映射及按进程/主机关系选择 |
| [源码：scheduler_factory.cc](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/scheduler/scheduler_factory.cc) | Classic/Choreography 实现选择 |

以上为文档与静态源码核对，未编译运行或连接实车。
