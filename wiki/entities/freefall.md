---
type: entity
status: complete
project_id: freefall
updated: 2026-12-18
code: https://github.com/walidboulanouar/freefall
repository_owner: walidboulanouar
tags: [repo, agent, computer-use, voice, macos]
summary: "Freefall 是把语音或文字、屏幕和辅助功能信息接到模型，再由桌面客户端执行鼠标和键盘动作的桌面智能体。"
original:
  - ../../sources/repos/freefall.md
sources:
  - ../../sources/repos/freefall.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/agent-planning-feedback.md
---

# Freefall：语音驱动的桌面智能体 | Voice-Driven Desktop Agent

## 一句话定义

Freefall 让用户说出或键入任务，由模型读屏并生成动作，桌面客户端替用户点击、键入和滚动，再根据新画面继续。它控制软件界面，不是机器人控制器。

## 英文缩写速查

| 缩写 | 英文全称 | 在本项目中 |
| --- | --- | --- |
| STT | Speech-to-Text | 将麦克风音频转成指令文本 |
| AX | Accessibility | 读取界面语义、定位可操作元素 |
| MCP | Model Context Protocol | 将部分 Freefall 能力提供给其他代理 |

## 为什么重要

它展示了如何把模型规划和执行权限分开：模型提议下一步，本地客户端决定动作能否落地。对机器人智能体有借鉴意义，但像素坐标、界面元素和动作成功回执不能直接等同于机器人位姿、力反馈或安全认证。

## 核心机制

Swift 菜单栏客户端采集语音和屏幕；Python 会话协调模型与本地客户端。策划模型把输出流拆成逐行指令，运行循环解析并按模式、权限和确认结果筛选，执行后再读取变化。README 文档区分 **Dry-run**（不执行）、**Guide**（讲解标注）、**Background**（在目标应用内执行）与 **Drive**（使用真实鼠标键盘）。

```mermaid
flowchart LR
    U["语音转写或文字"] --> P["模型规划"]
    F["变化后的画面与界面信息"] --> P
    P --> G["解析指令并判断是否放行"]
    G -->|"允许执行"| E["桌面客户端"]
    E --> F
    G -->|"预演或需确认"| H["显示计划或询问用户"]
```

## 工程实践

截至官方 v0.3.0，macOS 主线要求 **Apple Silicon + macOS 14 或更高**，不支持 Intel Mac；Windows/Linux 为预览，不能假定与 Swift 原生应用同等功能。验证时先跑离线 Demo 或 Dry-run；它只能证明演示或预演链路可达，不代表真实桌面任务成功。项目许可证为 MIT。

### 源码运行时序

由 [Session](https://github.com/walidboulanouar/freefall/blob/2a563a4d4ed8cb9bc462d7e97de3753e4363d534/src/freefall/server/session.py) 管理音频转写、任务和确认回复，[Brain](https://github.com/walidboulanouar/freefall/blob/2a563a4d4ed8cb9bc462d7e97de3753e4363d534/src/freefall/brain/loop.py) 运行模型流、动作分发和重新规划。固定提交对连续三轮全部被拒绝的情况增加停止条件；这不是通用任务成功判定。

```mermaid
sequenceDiagram
    participant A as 桌面客户端
    participant S as Session
    participant B as Brain
    participant P as 所选模型
    A->>S: 任务及屏幕观测
    S->>B: 启动规划循环
    B->>P: 发送上下文及所需画面
    P-->>B: 流式返回动作行
    alt 需确认
        S-->>A: 请求用户确认
        A-->>S: 返回选择
    end
    B-->>A: 分发通过检查的动作
    A-->>S: 执行反馈及变化画面
```

## 局限

- **本地应用不等于数据不出机。** 远程规划可发送截图、任务及当前应用的可访问性文本；语音转写和 Live 可能另走服务。单应用私密模式缩小画面范围，不等于禁用上传。要验证全本地配置，需分别核对规划、语音及其他启用的模型路径。
- 确认机制、停止键和预演是操作护栏，不是任意任务成功或不可逆动作零误触的保证。本次仅静态核对，未安装、授予系统权限或实测桌面。

## 关联

- [智能体工具使用接口](../methods/agent-tool-use-interface.md)：对比结构化工具协议与基于界面动作的执行接口。
- [智能体规划与反馈](../methods/agent-planning-feedback.md)：对照重新观测、动作回执与任务终止的判据。

## 参考来源

- [Freefall 官网](https://freefall.run/) · [固定版本源码归档](../../sources/repos/freefall.md)

## 继续阅读

先读[官方数据流与隐私说明](https://github.com/walidboulanouar/freefall/blob/2a563a4d4ed8cb9bc462d7e97de3753e4363d534/README.md#what-leaves-your-computer)，再把预演、真实执行和人工中止分别设为验收项。
