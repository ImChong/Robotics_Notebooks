---
type: entity
project_id: clank-bot
project: https://heyclank.dev
code: https://github.com/jon-lange/clank-bot
repository_owner: jon-lange
tags: [repo, hri, speech, rust, raspberry-pi, robot-agent]
status: complete
updated: 2026-12-31
summary: "Rust 桌面交互机器人，Pi5 本地语音视觉、可选云端 AI 与 MCP，经 RP2040 低层舵机接口转头点头；完整实体尚在建设。"
original: ../../sources/repos/clank-bot.md
sources:
  - ../../sources/repos/clank-bot.md
  - ../../sources/sites/clank-bot.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/robot-agent-harness.md
---
# Clank Bot：Rust 桌面具身 AI 伙伴

## 一句话定义

用本地音视频感知、可切换文本模型、屏幕表情及两轴运动控制构成桌面交互机器人，同时提供有边界的 MCP 和编码智能体接入。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ASR | Automatic Speech Recognition | 本地识别语音转文本 |
| TTS | Text-to-Speech | 文本合成语音 |
| MCP | Model Context Protocol | 配置工具与交互接口 |
| PWM | Pulse Width Modulation | 舵机脉宽 |
| USB | Universal Serial Bus | 电机板通信 |

## 为什么重要

桌面人机交互将感知、模型、工具、表情与低层运动解耦，适于检验局部工具许可、打断、消息持久化与实际执行边界。

## 核心信息

| 项目 | 内容 |
|---|---|
| 团队 | Jon Lange 独立项目 |
| 仓库 | Apache-2.0（第三方许可另核），2026-12-28 建仓 |
| 计算与执行 | Raspberry Pi5 4GB / 可用 Mac 窗口；双舵机 + RP2040、独立供电 |
| 外形与费用 | 124×185 mm；约340美元电子件（2026-12-28估价，非当前报价） |
| 证据 | 作者明确首个完整实体尚在建，演示为动画；无公开论文/独立量化实机评测 |

## 核心原理与流程总览

- 本地 TinyASR、唤醒监听、手势与物体观察；文本模型可选择外部服务或自己的兼容 API。语音转文本、脸部检测、手势识别和定时器本地，LLM 文本及按需照片、云端 TTS 需考虑隐私。 
- Robot 事件循环管理 listening/thinking/speaking、空闲、提醒、访问者和退出。文本知识技能与 MCP 真实操作分离。MCP 只向已配置服务暴露允许的工具；非每次二次确认，避免为未知工具放权。编码助手回读、确认后任务进入独立分支，非自动合并。
- Pi 侧视觉注意选择头部目标，经 USB 链路运行独立 RP2040 运动板；无 0.5s 新 Aim 则 halt，5s 后停止脉冲输出。源码目标 tick 5ms、PWM 20ms 刷新，不等于实机通信或控制验收。

```mermaid
flowchart LR
 M["麦克风/相机/按钮"] --> R["本地感知和事件循环"]
 R --> B["Brain / 对话及工具路由"]
 B --> A["选定 LLM 或本地服务"]
 B --> G["授权工具 / Bots / 人工确认的编码任务"]
 A --> T["语音合成 / 表情"]
 R --> H["头部 pan / tilt 目标"]
 H --> U["USB -> RP2040 Board"]
 U --> S["限幅、超时、双舵机 PWM"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant Main as main.rs start
  participant R as robot/mod.rs Robot
  participant E as Listener / Eyes
  participant B as Brain
  participant O as Mouth / Shared View
  participant M as neck/motors.rs
  participant F as firmware/main.rs Board
  Main->>R: spawn run(events)
  R->>E: next / wake / listen
  E-->>R: transcript or event
  R->>B: route / answer_aloud
  B-->>O: spoken parts and view
  par 视觉头部跟随
    E->>M: pan / tilt target
    M->>F: USB Aim / Fit
    F->>F: Board.step, timed PWM and halt
  and 输出与中断
    O-->>R: spoken / called flag
  end
```

实际入口 `cargo run --release`，Pi 服务配置另见官方 setup。固件控制只接 pan/tilt 与按钮，轮子/手臂是 wishlist。当前未编译或实机试验。

## 评测与工程实践

- 官方旧语音模型在 4GB Pi5、相机麦克风屏幕打开但电机未接：idle ~21% CPU，0.7–0.8GB；单句转录约0.4秒、CPU峰90%、~0.95GB。当前 TinyASR 下载文件约34MB，但旧数据不能证明新模型延迟。2GB 规格为推算。
- 作者 docs/using.md 的看打印试验 140张单一打印机照片，识别51/69失败且无误报，非闭环安全检测，软件不能停打印机。说话人跟随仅画面测试、默认关。 
## 局限与风险

- 身份由人脸识别的近两分钟状态判定，照片可欺骗，不能用于门禁。文本、记忆和必要照片可能发送到选定模型；局域网远程屏幕/聊天不加密。编码助手限制依赖底层代理，用户自定义命令需另核。
- 先读取硬件官方最新说明：完整头部屏幕与 Pi 安装尺寸已有修订待出，勿凭动画或 CAD 宣称实物可用；先软件独立或单组件桌面验收。
- 截至核查只做固定源码与硬件/数据说明静态核对，未执行 GPU、Rust 编译、真机或外部智能体服务。

## 关联页面

- [语音交互方法](../methods/humanoid-voice-interaction.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [智能体机器人纵深](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方仓库与源码核查](../../sources/repos/clank-bot.md)
- [官网](../../sources/sites/clank-bot.md)

## 推荐继续阅读

- [官方使用说明](https://github.com/jon-lange/clank-bot/blob/2f8c47e1022dc58280c26a5c172bcd41b40efc6b/docs/using.md)
- [隐私边界](https://github.com/jon-lange/clank-bot/blob/2f8c47e1022dc58280c26a5c172bcd41b40efc6b/docs/privacy.md)
