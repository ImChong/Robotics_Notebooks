# LocalMaxxer：小显存 MoE 推理与本地 Agent

- **类型：** 开源推理引擎及桌面应用
- **项目页：** <https://localmaxxer.org/>
- **仓库：** <https://github.com/LocalMaxxer/LocalMaxxer>
- **版本与许可：** 0.3.0，MIT（模型与组件各自许可）；[固定提交 9e79fe78](https://github.com/LocalMaxxer/LocalMaxxer/tree/9e79fe7884d0c8d0e74fcb51e85db691d7022f88)
- **维护者：** LocalMaxxer contributors（Cargo.toml 与 LICENSE）
- **核验日期：** 2026-12-28
- **核对范围：** 固定提交 README 全部 604 行、LICENSE、官网公开产品说明、Cargo.toml、catalog.rs、deepseek/live.rs 的 MoE 和模式切换段落、standin.rs 代理专家、tiers.rs 缓存与 turbo.rs drafter、runtime.rs 相关生成段落。未下载大模型或安装应用，未运行 GPU、浏览器试玩或验证全部底层内核。
- **通读：** 已完成
- **知识节点：** [LocalMaxxer](../../wiki/entities/localmaxxer.md)

## 官方资料

- [README](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/README.md)
- [模型 catalog](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/engine/src/catalog.rs)
- [DeepSeek 执行路径](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/engine/src/deepseek/live.rs)
- [低秩专家 standin](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/engine/src/deepseek/standin.rs)
- [官网跑分与示例入口](https://localmaxxer.org/)

## 核对结果

- 作者 README 声称 Windows/Linux RTX3060 8GB 或 RX6600 8GB 上 Qwen4 对话 100 tok/s、Agent 70 tok/s、prefill 240 tok/s；M4 16GB 40 tok/s。其余硬件表未逐项指明完整测试协议；不要当成所有型号实测。
- Qwen4 35B-A3B 量化包 23.4/32.9/42.4/49GB；DeepSeek V4.1 Flash UD-IQ1_S 235.9GB，建议 8GB VRAM、16GB RAM、NVMe；其 Turbo 峰值30、通常15–20，关闭 Turbo 1–3 tok/s。原作者称 700B+，catalog 的专家、共享主体、embedding、side table 单独列出，不能仅凭宣传数字推断具体模型全部参数。
- 关键源码区别：deepseek/live.rs Mode::Fast 允许部分专家使用低秩 INT8 standins，Mode::Exact 移除 standins 和 drafter；moe 分流 GPU 命中、CPU 真专家、SSD 等待及 fake 近似输出，runtime.rs Turbo 分支还可能修改 logits。不能将所有 Turbo 速度解释为保持精确目标分布的经典投机解码。
- 独立读取 Cargo 版本、catalog 量化包大小以及真实代码的 Mode::Exact / standin 分支三项静态断言通过。无 Rust/Vulkan 编译、闭环生成或模型质量测试；没有 RTX3070 实测。
