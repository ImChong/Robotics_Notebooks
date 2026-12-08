---
type: entity
tags: [middleware, serialization, protobuf, networking, systems-engineering, google, grpc, idl]
status: complete
updated: 2026-12-07
related:
  - ../concepts/remote-procedure-call.md
  - ../concepts/lcm-basics.md
  - ../concepts/network-protocol-stack.md
  - ./grpc.md
  - ./onnxruntime.md
  - ../overview/hub-communication.md
sources:
  - ../../sources/repos/protobuf.md
  - ../../sources/sites/protobuf-dev-docs.md
  - ../../sources/sites/grpc-io-docs.md
summary: "Protocol Buffers：Google 开源的跨语言结构化数据序列化与 IDL；.proto + protoc + wire format；gRPC 默认载荷，机器人中用于服务 API 与配置持久化，不适合 1 kHz 关节流。"
original:
  - ../../sources/repos/protobuf.md
---

# Protocol Buffers（Protobuf）

## 一句话定义

**Protocol Buffers** 是 Google 开源的 **语言中立、平台中立** 结构化数据 **序列化机制**：用 **`.proto` IDL** 定义 `message`/`enum`/`service`，经 **`protoc`** 生成多语言类型与编解码代码，线上/磁盘交换 **紧凑二进制 wire format**；[gRPC](./grpc.md) 的默认 IDL 与载荷格式。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Protobuf | Protocol Buffers | 本页序列化与 IDL 体系 |
| IDL | Interface Definition Language | `.proto` 中的类型与服务定义 |
| TLV | Tag-Length-Value | wire 上 field number + type + payload |
| gRPC | gRPC Remote Procedure Calls | 常用 Protobuf 作 RPC 契约与消息体 |
| JSON | JavaScript Object Notation | 常见对照：人类可读但更大更慢 |
| ONNX | Open Neural Network Exchange | 模型格式亦基于 protobuf 描述 |

## 为什么重要

- 边云 **模型服务、gRPC 后端、部分采集桥**（如 Etherban）默认 Protobuf 契约——不懂字段演进与 wire 行为会导致 **静默兼容失败** 或 **版本漂移**。
- 与 [LCM](../concepts/lcm-basics.md) / ROS message 同属「**强类型 + 代码生成**」，但 Protobuf 优化 **RPC 与持久化**，不是 DDS/LCM 的 pub/sub 替代品。
- [ONNX Runtime](./onnxruntime.md) 等栈 **钉扎 protobuf 版本**（如 6.33.5）；升级 runtime 时需一并理解格式依赖。

## 核心原理

| 组件 | 作用 |
|------|------|
| `.proto` | 声明 `message`、`enum`、`service`、字段号与 cardinality |
| `protoc` | 编译 `.proto` → Java/C++/Python/Go/… 类型与序列化 API |
| 运行时库 | `writeTo` / `ParseFrom*`、Builder 模式等 |
| Wire format | Varint + TLV；未知字段可跳过 → **向后兼容** |

```mermaid
flowchart LR
  subgraph def [定义层]
    P[.proto 文件]
  end
  subgraph build [构建时]
    C[protoc 编译器]
    G[生成语言类 / gRPC stub]
  end
  subgraph run [运行时]
    W[序列化 writeTo]
    B[字节流 / 网络]
    R[反序列化 parse]
  end
  P --> C --> G
  G --> W --> B --> R
```

### 兼容演进（官方 Overview）

- **新增字段**：旧代码 **忽略** 未知 field；新代码读旧消息时新字段为 **默认值**。
- **删除字段**：旧代码见 default / 空 repeated；**必须 reserve 字段号**，禁止复用。
- **不适合**：单消息 **> 数 MB** 且需整包进内存；需 **不解析直接比较** 二进制；大 float 数组科学计算；要求 **正式国际标准** 的合规场景。

### Wire 编码要点

- 每条记录：**field number + wire type + payload**（TLV）。
- 整数多用 **varint**（小值省字节）。
- 同一逻辑消息可有 **多种合法二进制形态** → 比较语义须 **parse 后** 比字段值。

一手：[protobuf.dev Overview](../../sources/sites/protobuf-dev-docs.md)；[Encoding 指南](https://protobuf.dev/programming-guides/encoding/)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 命令行
  participant M as protoc main
  participant C as CommandLineInterface
  participant D as 描述符与生成器
  U->>M: 传入 proto 文件和生成选项
  M->>C: 注册内建生成器并调用 Run
  C->>D: 解析输入与导入依赖
  C->>D: 调用目标语言生成器
  D->>U: 写出生成文件
```

图选用 protoc 编译路径。消息序列化与反序列化发生在生成代码和目标语言运行库。

> 核对依据（2026-12-07）：[`protocolbuffers/protobuf@b99a73c4`](https://github.com/protocolbuffers/protobuf/tree/b99a73c4629631936fd9e46624d730cbdea31f51) 的 [`src/google/protobuf/compiler/main.cc`](https://github.com/protocolbuffers/protobuf/blob/b99a73c4629631936fd9e46624d730cbdea31f51/src/google/protobuf/compiler/main.cc)、[`src/google/protobuf/compiler/command_line_interface.cc`](https://github.com/protocolbuffers/protobuf/blob/b99a73c4629631936fd9e46624d730cbdea31f51/src/google/protobuf/compiler/command_line_interface.cc)。

## 工程实践

### 开源状态（2026-09-17）

- **已开源**：[protocolbuffers/protobuf](https://github.com/protocolbuffers/protobuf) **BSD-3-Clause**；~72k★。
- **`protoc`**：优先从 [Releases](https://github.com/protocolbuffers/protobuf/releases) 下载 `protoc-$VERSION-$PLATFORM.zip`；C++ 从源码见 `src/README.md`。
- **语言运行时**：Python `pip install protobuf`、Java Maven 等；Go/JS/Dart 见独立仓（README 语言表）。

### 快速落地

1. 写 `.proto` → **`protoc`**（+ gRPC plugin 若做 RPC）生成代码。
2. **字段号稳定**：生产后勿改号；删字段 **reserve**。
3. **与 gRPC 联用**：`service` + `rpc` 定义 API；见 [gRPC 实体](./grpc.md)。
4. **机器人分工**：**服务面 / 配置 / 边云 API** 用 Protobuf+gRPC；**≥500 Hz 关节/IMU 流** 改 [LCM](../concepts/lcm-basics.md) / SHM / 总线。
5. **版本钉扎**：与 ORT、自定义工具链一并锁定 `protoc` 与 runtime 版本；跨语言项目共享同一份 `.proto`。

## 局限与风险

- **非自描述**：无 `.proto` 无法完整解释任意二进制（虽有反射 schema，仍依赖定义文件）。
- **消息尺寸**：官方建议单包 **数 MB 以内**；更大应分片或换格式。
- **无内置压缩**：需外层 gzip/zip；图像等应用专用格式更小。
- **与 ROS/DDS 不互通**：`.proto` ≠ `.msg`/IDL；桥接须显式转换层。
- **标准地位**：事实工业标准但 **非 ISO/IETF 正式标准**；强合规场景需评估。

## 关联页面

- [gRPC](./grpc.md)
- [远程过程调用（RPC）](../concepts/remote-procedure-call.md)
- [LCM 基础](../concepts/lcm-basics.md)
- [网络协议栈](../concepts/network-protocol-stack.md)
- [ONNX Runtime](./onnxruntime.md)
- [通信协议知识链](../overview/hub-communication.md)
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：Protobuf 为机器人系统的边云服务接口、配置持久化与跨语言数据采集桥提供强类型 IDL 与紧凑二进制序列化支持。
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：Protobuf 作为 gRPC 默认消息载体以及 ONNX 模型格式的描述基础，广泛应用于具身模型推理服务的接口定义与权重序列化。

## 参考来源

- [sources/repos/protobuf.md](../../sources/repos/protobuf.md)
- [sources/sites/protobuf-dev-docs.md](../../sources/sites/protobuf-dev-docs.md)
- [gRPC 官方文档（Protobuf 默认 IDL）](../../sources/sites/grpc-io-docs.md)

## 推荐继续阅读

- Overview：<https://protobuf.dev/overview/>
- Encoding：<https://protobuf.dev/programming-guides/encoding/>
- Getting started：<https://protobuf.dev/getting-started/>
- 仓：<https://github.com/protocolbuffers/protobuf>
