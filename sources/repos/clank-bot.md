# Clank Bot 官方仓库

- **仓库：** https://github.com/jon-lange/clank-bot
- **项目：** https://heyclank.dev
- **固定提交：** 2f8c47e1022dc58280c26a5c172bcd41b40efc6b（2026-12-31 核对）
- **作者：** Jon Lange
- **许可：** Apache-2.0；第三方字体、唤醒/ASR、视觉模型分别有许可。
- **核对范围：** README、官网、docs/setup/using/privacy/skills/gadgets/coding-agent/grok-bots、hardware README/build guide 的硬件说明及未完工限制，Rust main、robot、answering、brain、mind、motor link、board、firmware 入口及单元测试定义。未编译、未连接摄像头或实物，未执行业务/网络动作。
- **通读：** 已完成

## 运行路径与证据边界

- Mac 软件窗口或 Raspberry Pi 5 上 `cargo run --release`。 `crates/clank/src/main.rs::start` 建 Brain、Eyes、Listener、Speaker、Shared 与 Robot，创建线程 `Robot::run` 和屏幕或手机显示；Robot::next 等队列、看护与本地唤醒；exchange 录音、transcribe、route；respond/think_and_speak 调用 Brain::answer_aloud 与输出语音线程，按需 photo，允许唤醒词中止、手势和按钮等事件。默认每次文本请求远端 AI，可配本地服务，非端到端原生全双工模型。
- `neck/motors.rs::drive` 获取最新目标，经 USB 发送 Order；`firmware/src/main.rs` 解析行、调用 Board::obey 和 step（目标 tick 5 ms），PWM 20 ms 周期；`crates/clank-motion/src/board.rs` 0.5s 无有效 Aim -> halt，5s 停止输出、限脉宽变化。是源码行为，不是完整硬件实测或安全认证。单测包含断连、重插、限幅、按键去抖；本次仅静态核查。
- 脸部向量本地存储，不应当作身份认证；官方指出照片可欺骗，熟人间未必隔离。语音转文本本地，文本/记忆及必要照片传所选 AI，TTS 可云端或本地；手机画面及机器人互聊在可信局域网、不加密。技能只影响文本不运行脚本；MCP 仅允许列出工具但文档明确危险操作不应列入，工具调用并非逐次确认。编码请求需回读确认，默认不 merge，外部自定义命令不能继承 Claude Code 沙箱。
- 硬件 BOM 为 Pi5 4GB、广角相机、HyperPixel、RP2040、两个舵机；官网 124×185mm，约340美元电子件（2026-12-28价格，未含耗材/税运），约15小时打印估计。首台完整实体仍在建，动画不是实机，head/Pi feet 待修正；早期 Pi5 4GB、旧 ASR、无电机条件下作者测 idle 21% CPU、0.7–0.8GB，转录句子0.4s、峰约90%、0.95GB；不是当前端到端实测。无论文或独立验收。
- [官网核对](../sites/clank-bot.md)
