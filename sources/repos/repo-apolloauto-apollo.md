# ApolloAuto/apollo：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ApolloAuto/apollo
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b` 下的 `README.md`、`LICENSE`、`apollo.sh`、`cyber/mainboard/mainboard.cc`、`cyber/mainboard/module_controller.cc`、`cyber/node/node.h` 与 `cyber/node/node.cc`。
- **通读：** 已完成
- **核对的提交：** `9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b`
- **README：** https://github.com/ApolloAuto/apollo/blob/9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b/README.md
- **维护方短描述：** An open autonomous driving platform
- **核对结论：** Apollo 是基于 Apache-2.0 协议开源的模块化自动驾驶软件与系统平台，README 涵盖从 Apollo 1.0 至 11.0 的功能演进与 Docker/Bazel 开发环境前置要求（支持 x86_64 与 aarch64、CUDA 11.8 与 Ubuntu 18.04/20.04/22.04）。工程构建与质量检查统一由根目录脚本 `apollo.sh` 驱动（提供 `build`、`build_gpu`、`test`、`lint` 等子命令），运行时核心基于自主实现的中间件 Cyber RT（`cyber/`）：`mainboard` 进程解析 DAG 配置并通过 `ModuleController` 动态加载各算法模块的共享库及组件（`ComponentBase`），各模块通过 `cyber::Node` 提供的 Channel 发布/订阅与 Service 客户端/服务端通信协同。README 免责声明明确指出开源版本仅包含模型、算法与流程源码，商业化部署需另行集成网络安全防御策略。

## 已核对的关键文件

- [README.md](https://github.com/ApolloAuto/apollo/blob/9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b/README.md)
- [apollo.sh](https://github.com/ApolloAuto/apollo/blob/9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b/apollo.sh)
- [cyber/mainboard/mainboard.cc](https://github.com/ApolloAuto/apollo/blob/9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b/cyber/mainboard/mainboard.cc)
- [cyber/mainboard/module_controller.cc](https://github.com/ApolloAuto/apollo/blob/9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b/cyber/mainboard/module_controller.cc)
