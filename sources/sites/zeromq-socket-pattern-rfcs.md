# ZeroMQ socket 消息模式 RFC 核对

- **类型：** 项目官方协议规范
- **原文：** [28 REQREP](https://rfc.zeromq.org/spec/28/)、[29 PUBSUB](https://rfc.zeromq.org/spec/29/)、[30 PIPELINE](https://rfc.zeromq.org/spec/30/)、[31 EXPAIR](https://rfc.zeromq.org/spec/31/)
- **核对范围：** 通读上述四份稳定规范的设计目标、socket 行为、帧与队列规则。本次不声称通读完整 ZeroMQ Guide 或核查所有语言绑定；ZMTP 成帧参考 [23 ZMTP 3.0](zmq-rfc-zmtp-3.md)。
- **通读：** 已完成

## 关键差异

- REQ/REP 对收发有严格交替约束；DEALER/ROUTER 提供异步构件，但这样做不等于应用已有请求重试与去重。
- PUB 在对应订阅者队列耗尽时可丢弃报文而不阻塞；首帧前缀决定订阅匹配，过滤位置依赖传输。晚加入的订阅者不应把消息流当作状态快照。
- PUSH 在有可用队列的 PULL 对端间轮询；无可用队列时可能阻塞或返回错误，断连时对应队列可丢失。PAIR 面向一对一互联，主要用于进程内线程，不是通用可靠 RPC。
