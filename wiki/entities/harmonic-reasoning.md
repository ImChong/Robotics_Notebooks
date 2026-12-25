---
type: entity
project_id: harmonic-reasoning
code: https://github.com/houlong-xiong/Harmonic-Reasoning
repository_owner: houlong-xiong
tags: [repo, vla, flow-matching, action-chunking, inference, scheduling, pytorch]
status: complete
updated: 2026-12-25
original:
  - ../../sources/repos/harmonic-reasoning.md
sources:
  - ../../sources/repos/harmonic-reasoning.md
related:
  - ../methods/action-chunking.md
  - ../methods/vla.md
  - ./generalist-gen0.md
  - ./paper-pi05-open-world-vla.md
  - ./paper-flashvla.md
  - ./paper-legato.md
  - ./paper-agentic-2510-26742.md
summary: "Harmonic-Reasoning 是独立 OpenPI PyTorch 改造：训练用阶梯式流时间，滚动去噪每次输出动作块；异步调度多视觉语言 worker、动作专家和执行。"
---

# Harmonic-Reasoning：阶梯流匹配与连续滚动动作 | Harmonic Reasoning for Reactive VLA Policies

## 一句话定义

训练时让近未来动作处在低噪声、远未来动作处在高噪声，推理期每次只做一次 Euler 更新并执行最前一块，再把剩余动作移前、尾部补噪。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| VLM | Vision-Language Model | 视觉语言编码 |
| DiT | Diffusion Transformer | 动作去噪模块 |
| KV | Key-Value cache | 注意力键值缓存 |
| IPC | Inter-Process Communication | 进程间通信 |
| RTC | Real-Time Chunking | 实时块拼接方法 |
| RMS | Root Mean Square | 均方根归一化 |

## 为什么重要

长动作块等待时间长，频繁独立重采样又可能造成行为跳变。保留仍在去噪的远期动作，每次修订近端输出，为感知和执行并行提供一种单 checkpoint 方案。此项目由独立开发者基于 OpenPI 实现，GEN-0 原始博客仅启发概念，不是官方源码、模型或论文复现。

## 核心信息

| 项 | 内容 |
|---|---|
| 维护者 | houlong-xiong（GitHub） |
| 来源 | 独立开源仓库，2026-12-23 创建 |
| 固定提交 | e7fad6c82ab7f6182faee17579b5ec255ea7ae16 |
| 开放程度 | PyTorch 训练、同步/异步推理、ROS2 Acone 示例与单元测试；未见独立训练权重、数据集或量化实机评测公开 |
| 许可 | Apache-2.0；Gemma 组件另行许可 |

## 核心机制

H=K×S（默认 H50、K5、S10）。第 k 块时间为 (k+1)/K，故模型每次监督 0.2、0.4、0.6、0.8、1.0 五级噪声；模型空间 action_dim=32。训练目标为 noise-action，MSE 监督速度；pi05 通过 per-token adaRMS 条件，block-causal mask 默认关闭。阶梯时间一致不等于训练时独立噪声与异步执行产生的实际动作分布完全一致。

滚动更新 x'=x-v/K 后取前 S=10 条，后40条向前移、补10条新噪声。每个动作块名义经过5次更新，但最新 cache 可重复，不能说必有五个独立新相机帧。首次使用同一初始观测做4次 warmup（丢弃这4块）和一次输出更新。训练需启用 harmonic_enabled，未验证 off-the-shelf checkpoint 可直接获得相同表现。

## 流程总览

```mermaid
flowchart TD
  A["训练：H50 动作块"] --> B["K5 阶梯噪声"]
  B --> C["流匹配速度监督"]
  C --> D["统一 VLA checkpoint"]
  E["异步相机/本体观测"] --> F["多个 VLM worker"]
  F --> G["latest-ready KV cache"]
  D --> F
  D --> H["DiT 单次 Euler 更新"]
  G --> H
  I["H50 滚动缓冲"] --> H
  H --> J["输出前 S10"]
  H --> K["剩余块移前 + 尾补噪"]
  K --> I
  J --> L["动作 FIFO"]
  L --> M["定频执行并重复发送目标"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant E as ROS2 Environment
  participant S as Sensing thread
  participant V as VLM workers
  participant D as DiT stream
  participant Q as ActionQueue
  participant X as Executor thread
  E->>D: reset + 初始状态
  D->>V: 初始观测
  V-->>D: PrefixCache
  D->>D: buffer reset + K-1 warmup
  loop steady stream
    S->>E: get_observation
    S->>V: 观测 + capture_time
    V-->>D: 已完成 KV/state
    D->>D: 保留单调较新 cache
    Q-->>D: queue length <= lead_steps
    D->>D: harmonic_denoise + buffer.roll
    D->>Q: decode 并追加 S 动作
    X->>Q: pop 一条
    X->>E: 有动作时 apply_action
  end
```

以 streaming.py、rolling.py、policy.py 与 ROS2 example 的实际模块为据。没有等到新 cache 才允许输出的约束，重复使用 cache 会计数。同步入口 serve_policy.py 则一请求一前向，客户端执行整个 S 块再请求。

## 接口、频率与验证

| Acone / ARX X5 公开示例 | 具体条件 |
|---|---|
| 观测 | 三路 RGB 224×224、12 维关节角 + 2 维夹爪，以及 prompt |
| 原始 action/state 顺序 | 0–5 左臂，6 左夹爪，7–12 右臂，13 右夹爪；模型空间补齐 32 |
| 单次输出 | 10×14 解码后的目标；默认臂差分动作由 cache 的 captured state 还原目标，夹爪绝对值 |
| 观测采样 | camera_fps/S；默认 30/10=3Hz 的软件取样，不是相机硬件同步 |
| 执行 | 默认 control_hz=30，理想稳态块消费 3Hz；队列 lead_steps=1 |
| 通讯 | send_hz=150 重发最近关节目标，不是模型推理或 PD 频率 |
| 其他本体 | Franka 每腕 xyz+欧拉角 sin/cos 9 维加1夹爪，两腕输出20维，不是关节角 |

未见官方基准实测成功率、端到端延迟或独立发布训练权重。代码包含 tiny deterministic CPU 单元测试；本次运行固定源码 AST 提取的队列和缓存选择纯 CPU 检查，用标准库队列的 synthetic 数据验证 FIFO、lead 门槛、迟到/旧 episode 缓存拒绝及满队列替换，均通过。这不是上游全套 pytest（执行环境缺 torch/transformers/jax），不代表模型推理、真机执行或 CUDA IPC 已验证。

## 工程实践

- [官方源码](https://github.com/houlong-xiong/Harmonic-Reasoning) 提供 pi05_harmonic_aloha/acone/franka 配置，30k 训练步及占位数据/权重路径；需准备匹配的数据与归一化统计，转换基座 checkpoint，使用 PyTorch 训练。Python>=3.11、torch2.7.1、transformers4.53.2 和指定 patch；JAX harmonic 模型不支持。
- 多 worker 各有 policy，显存不能按单 checkpoint 文件估算；DiT 侧 VLM 可移到 meta，仍需实测实际资源、缓存传输、warmup、队列 starvation 等。
- ROS2 env.reset 清空当前命令，warmup 的 hold 表示模型缓冲初始化，不保证 warmup 期间真正执行位置保持。读取的是各传感器最近引用，capture_time 在取到观察后记录，未硬同步/核验源时间戳。队列为空时没有新 apply_action，ROS2 重发旧目标，未实现独立 watchdog 停机契约。
- state-dependent decode 采用对应 cache 的 state，实际滚动块沿用模型空间数值；应独立验证坐标重基准和缓存陈旧对动态任务的影响，再做硬件验收。

## 局限与风险

GEN-0 原博客没有公开这种具体的阶梯公式或实现，不能把 Generalist's 27万小时预训练、99%特定实机表现等迁移成该仓库成绩。仓库的 Apache-2.0 不自动覆盖 Gemma、基座权重和第三方数据使用条件。CPU scheduler 检查不等于机器人闭环验证。

## 关联页面

- [Action Chunking](../methods/action-chunking.md) · [VLA](../methods/vla.md)
- [GEN-0](./generalist-gen0.md)：原概念的官方博客。
- [π0.5](./paper-pi05-open-world-vla.md)
- [FlashVLA](./paper-flashvla.md) · [Legato](./paper-legato.md) · [RTC](./paper-agentic-2510-26742.md)：不同训练/执行机制，不能直接对照不同协议指标。
- [VLA 纵深路线](../../roadmap/depth-vla.md)

## 推荐继续阅读

- [固定提交的完整技术说明](https://github.com/houlong-xiong/Harmonic-Reasoning/blob/e7fad6c82ab7f6182faee17579b5ec255ea7ae16/docs/harmonic_reasoning.md)
- [GEN-0 官方博客](https://generalistai.com/blog/gen-0)

## 参考来源

- [源码及上游边界归档](../../sources/repos/harmonic-reasoning.md)
