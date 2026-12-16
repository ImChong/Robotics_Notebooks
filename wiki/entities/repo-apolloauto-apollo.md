---
type: entity
status: complete
project_id: repo-apolloauto-apollo
updated: '2026-12-10'
tags:
- repo
- github
summary: ApolloAuto/apollo 的仓库级技术解析；记录其自动驾驶软件栈架构、apollo.sh/Bazel 构建入口及 Cyber RT mainboard 动态组件加载机制与验证边界。
code: https://github.com/ApolloAuto/apollo
repository_owner: ApolloAuto
original:
- ../../sources/repos/repo-apolloauto-apollo.md
sources:
- ../../sources/repos/repo-apolloauto-apollo.md
related:
- ./apollo-cyber-rt.md
- ../methods/trajectory-optimization.md
- ../methods/model-predictive-control.md
---

# apollo 仓库详情 | ApolloAuto/apollo

## 一句话定义

`ApolloAuto/apollo` 是采用 Apache-2.0 协议开源的全栈模块化自动驾驶平台仓库，围绕自研运行时框架 Cyber RT 与 Bazel 构建体系组织感知、定位、预测、决策规划、控制与仿真工具链。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| DAG | Directed Acyclic Graph | Cyber RT 中用于声明模块共享库、组件类与上下游拓扑关系的配置文件 |
| RT | Runtime | Apollo 自研高性能分布式中间件 Cyber RT 的运行时简称 |
| RTK | Real-Time Kinematic | README 中 Apollo 定位系统（含室外 RTK 与室内 SLAM 无缝切换）采用的差分定位模式 |
| CAN | Controller Area Network | 线控车辆底盘通信总线（`apollo.sh` 中据此检测 ESD CAN 卡库） |

## 为什么重要

Apollo 是自动驾驶领域具有代表性的大型量产级参考代码库，覆盖了从线控底盘接入（CAN bus）、高精度地图与多传感器标定，到感知、预测、场景化规划（Planning）、控制（Control）及 Dreamview+ 可视化调试的完整闭环。其从早期 ROS 迁移至自研 Cyber RT 组件化调度器与 Bazel/Docker 容器化研发流的设计，对多传感器高吞吐机器人系统的工程架构具有重要参考价值。

## 核心机制与资料入口

在提交 `9e1957d` 下，仓库的构建、文档与核心运行时呈现如下分层：

1. **全栈功能模块与版本演进（`README.md` & `docs/`）**：文档按安装、Quick Start、包管理（`03_Package Management`）、`CyberRT`、`Localization`、`Perception`、`Prediction`、`Planning`、`Decider`、`Control`、`Hardware Integration` 与 `Apollo Tool` 组织；截至 README 记录的 Apollo 11.0，支持 Dreamview+ 无鉴权工具访问及室外 RTK 与室内 SLAM 切换的 `slamlocalization`。
2. **容器化与脚本入口（`apollo.sh` & `docker/scripts/dev_start.sh`）**：仓库推荐在 Docker 开发容器（Ubuntu 18.04/20.04/22.04，CUDA 11.8 或 ROCm v5.1）内开发；`apollo.sh` 作为顶层统一命令行脚本，先校验 CPU 架构（`x86_64`/`aarch64`）、内存（>= 2.0 GB 提示）、GPU 平台与 ESD CAN 库状态，再分发至 `config`、`build`、`build_opt_gpu`、`test`、`lint`、`clean` 等构建与测试任务。
3. **Cyber RT 运行时与组件调度（`cyber/mainboard/` & `cyber/node/`）**：`mainboard.cc` 解析 `-d` 等参数获取 `DagConfig` 列表，调用 `apollo::cyber::Init(...)` 初始化运行时后实例化 `ModuleController`；`ModuleController::LoadModule` 读取 proto 格式的 DAG 文件，通过 `class_loader_manager_.LoadLibrary` 动态加载模块 `.so` 并创建 `ComponentBase`（含定时 `timer_components`）执行 `Initialize(...)`；各组件内部通过 `cyber::Node`（`node.h`/`node.cc`）创建 `Reader`/`Writer` 通道和 `Service`/`Client` 完成进程内/跨进程数据流转。

### 项目流程

```mermaid
flowchart LR
    A["dev_start.sh 启动开发容器"] --> B["apollo.sh config / build_opt_gpu (Bazel)"]
    B --> C["生成模块共享库 (.so) 与 mainboard 可执行文件"]
    C --> D["mainboard 加载各模块 DAG 配置"]
    D --> E["ModuleController 动态加载 ComponentBase"]
    E --> F["cyber::Node 通过 Channel / Service 协同执行"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "apollo.sh / mainboard"
    participant Args as "ModuleArgument"
    participant Cyber as "apollo::cyber"
    participant Ctrl as "ModuleController"
    participant Loader as "ClassLoaderManager"
    participant Comp as "ComponentBase / cyber::Node"

    CLI->>Args: ParseArgument(argc, argv) 解析 DAG 配置列表
    CLI->>Cyber: Init(argv[0], dag_info) 初始化全局配置与调度器
    CLI->>Ctrl: ModuleController(module_args) 与 Init()
    loop 遍历每个 DAG 配置文件
        Ctrl->>Ctrl: GetProtoFromFile(path, &dag_config)
        Ctrl->>Loader: LoadLibrary(module_library)
        Ctrl->>Comp: CreateClassObj<ComponentBase>() 并调用 Initialize(config)
        Comp->>Cyber: CreateNode / CreateReader / CreateWriter 注册通信通道
    end
    CLI->>Cyber: WaitForShutdown() 阻塞运行直至 SIGTERM
    CLI->>Ctrl: Clear() 清理并卸载组件
```

图依据：`apollo.sh`、`cyber/mainboard/mainboard.cc`、`cyber/mainboard/module_controller.cc` 与 `cyber/node/node.h`。

## 工程实践

- **硬件与算力前提**：README 要求至少 8 核 CPU 与 16 GB 内存，推荐 NVIDIA Turing 及以上显卡（驱动 >= 520.61.05，CUDA 11.8）或 AMD GFX9/RDNA/CDNA GPU；LibTorch 在 `arm64` 上升级至 1.11.0，而 `x86_64` 仍维持 1.7.0，升级代码后按说明需清理 `/apollo/.cache/{bazel,build,repos}` 并重启容器。
- **验证口径区分**：评估算法时应严格区分离线回放（Cyber record）、仿真闭环与线控实车道路测试（README 建议按 1.0 起逐步完成硬件集成标定与功能验证）。

## 局限

- 本页是对固定提交 `9e1957d` 的静态文件核对，仅检查了根目录文档、顶层脚本与 `cyber/mainboard` / `cyber/node` 核心源码，未覆盖 `modules/` 下全部感知/规划/控制算法子目录，也未在 Docker 容器内执行 Bazel 编译、单元测试或实车验证。
- 仓库采用 `Apache-2.0` 许可证，但 README 免责声明明确开源仓只包含算法与流程代码，未包含商业化车辆部署所需的网络安全防御组件。

## 关联页面

- [Apollo Cyber RT 运行时](./apollo-cyber-rt.md) — 组件 API、双输入触发语义与通信路径。

- [trajectory-optimization](../methods/trajectory-optimization.md)
- [model-predictive-control](../methods/model-predictive-control.md)

## 参考来源

- [上游 GitHub](https://github.com/ApolloAuto/apollo)
- [核对的 README](https://github.com/ApolloAuto/apollo/blob/9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b/README.md)
- [apollo.sh](https://github.com/ApolloAuto/apollo/blob/9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b/apollo.sh)
- [cyber/mainboard/mainboard.cc](https://github.com/ApolloAuto/apollo/blob/9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b/cyber/mainboard/mainboard.cc)
- [cyber/mainboard/module_controller.cc](https://github.com/ApolloAuto/apollo/blob/9e1957d05fbd59ba7ce2c0fbe471692d5d9b8d6b/cyber/mainboard/module_controller.cc)
- [档案与版本信息](../../sources/repos/repo-apolloauto-apollo.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
