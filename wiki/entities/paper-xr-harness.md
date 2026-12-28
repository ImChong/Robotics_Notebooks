---
type: entity
project_id: xr-harness
arxiv: "2612.26417"
project: https://x2robot.com/pages/xr-harness
code: https://github.com/X-Square-Robot/xr-harness
tags: [paper, agent-infrastructure, vla, robot-agent-harness, manipulation, x-square-robot]
status: complete
updated: 2026-12-28
summary: "以 RAP 三原语（Describe/Read/Write）统一异构本体发现与契约校验，并用 Brain/Cerebellum/Watcher/Monitor 四角色、ECP 与原子因果围栏协调跨时间尺度闭环，RoboDojo 达 93.9/92.2%。"
original: ../../sources/papers/xr-harness-arxiv-2612-26417.md
sources:
  - ../../sources/papers/xr-harness-arxiv-2612-26417.md
  - ../../sources/sites/xr-harness.md
  - ../../sources/repos/xr-harness.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
  - ../methods/coding-agent-verification-loops.md
  - ../tasks/manipulation.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# XR-Harness：面向物理基础模型的统一具身原语与跨时间尺度 Harness

[arXiv:2612.26417v2](https://arxiv.org/abs/2612.26417) · [项目页](https://x2robot.com/pages/xr-harness) · [GitHub（MIT）](https://github.com/X-Square-Robot/xr-harness)

## 一句话定义

通过可发现的机器人智能体协议 **RAP**（`Describe`/`Read`/`Write`）与解耦慢思考、高频控制、快速判定及视觉压缩的四角色异步运行时，将不同机器人硬件统一为可验证、可安全并发、可留痕学习的物理智能交互底座。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RAP | Robot Agent Protocol | 将本体能力/坐标系/绑定摘要运行时暴露的 gRPC 三原语协议 |
| ECP | Embodied Coordination Protocol | 跨 Brain/Watcher/Monitor 水平消息的异步协调协议 |
| TTFA | Time to First Action | 从指令下达至控制器接受首个非零运动指令的耗时 |
| VLA | Vision-Language-Action | 由 Cerebellum 执行并经 RAP 声明级协商的高频策略 |
| FPR | False Positive Rate | Monitor+鲜读完成判定实验中的假阳性率（0.0%） |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | XR-Harness: Unified Embodiment Primitives for Physical Foundation Models |
| 机构 | 自变量机器人（X Square Robot） |
| 版本 | arXiv:2612.26417v1（2026-12-16）/ v2（2026-12-19） |
| 核心组件 | `xr-brain/`（System 2）、`xr-cerebellum/`（System 1，含 Watcher/Monitor）、`rap-runtime/`（System 0） |
| 开源状态 | **已开源（MIT）**；含多机器人/仿真 RAP v3 适配器（RoboDojo、RoboTwin、X2Real、Unitree G1、MicroDuck、`mock`） |

## 为什么重要

在真实物理世界里，「文件不会自己移动」，而物体和相机流却在模型推理期间持续演化。硬编码 SDK、同步轮询多视角视频以及把「API 返回成功」当成「物体抓牢了」，是阻碍物理智能体落地的三大结构性瓶颈。

## 核心原理

1. **RAP 三原语与配置防过期**：
   - `Describe`：返回设备树、能力契约、坐标系与实时可用性；每条能力绑定公开 `contract reference` 与服务端计算的 `binding digest`。
   - `Read`：仅返回带源时间戳、时钟 ID 与坐标系溯源的实测数据（不伪造多路伪同步）。
   - `Write`：准入门检查合约与绑定摘要，换夹爪/重标定后旧指令被当场拒收；严格区分「指令准入 / 控制器完成 / 物理任务结果」。面向 VLA 做 `Direct` / `Converted` / `Unsupported` 声明级协商。
2. **四角色跨时间尺度与 ECP**：`Brain`（慢速长周期，唯一长期记忆写者）、`Cerebellum`（高频 VLA/原生控制）、`Watcher`（子任务触发器：ongoing/complete/recoverable/unrecoverable）、`Monitor`（纯观察无停机权，将滚动视频压缩为客观事实编年史）。水平消息经 ECP 溯源信封按优先级合并。
3. **原子因果围栏（Eq. 4）与可逆人类接管**：执行上下文 $K=(r,p,s,\rho,e,c)$（run、plan rev、step、runtime rev、authority epoch、correction episode）。仅当 $K_u = K_t$ 且 AI 仍持控制权才提交在途计划热更新，否则原子拒绝防竞态；搭配快慢双路 Trigger Router 降低常规 TTFA。人工接管时 `e ← e+1` 安全让权并在同一会话零重启恢复。
4. **统一物理时间轴经验管线**：将视频、动作、编年史、触发判定、重规划与接管区间对齐到同一单调时钟，仿真与真机产出同构训练轨迹。

## 流程总览

```mermaid
flowchart TD
  U["用户指令 + 实时观测"] --> TR["Trigger Router（快路径直发）"]
  U --> BR["System 2：XR Brain（慢速规划与唯一长期记忆）"]
  TR --> CER["System 1：XR Cerebellum（VLA / 原生控制）"]
  BR -.->|Eq.4 原子围栏热修| CER
  CER <-->|RAP Describe/Read/Write| RAP["System 0：RAP Runtime（异构机器人/仿真）"]
  RAP --> MON["Monitor（无停机权，视频→事实编年史）"]
  RAP --> WAT["Watcher（快速触发：推进/纠错/中止）"]
  MON -->|ECP 合并上下文| BR
  WAT -->|ECP 紧急中断/收据| BR
  HU["人类接管 (e←e+1)"] -.->|互斥控制权/零重启恢复| CER
```

## 源码运行时序图

对齐开源仓 `X-Square-Robot/xr-harness` 的 `./xr-harness` CLI 及 `xr-brain/`、`xr-cerebellum/`、`rap-runtime/` 三层模块布局。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as ./xr-harness CLI
    participant RAP as rap-runtime (System 0 gRPC)
    participant CER as xr-cerebellum (System 1 + Watcher/Monitor)
    participant BR as xr-brain (System 2 + xr-skills)
    CLI->>CLI: verify / configure --config var/site.json / install / doctor
    CLI->>RAP: 启动或接入 RAP v3 适配器 (mock / RoboDojo / G1 / X2Real)
    RAP-->>CER: Describe 设备树、能力契约与 binding digest
    BR->>CER: 委派子任务并挂接 Watcher
    loop 异步物理闭环
        CER->>RAP: Read (带时间戳溯源) / Write (校验 digest)
        RAP-->>CER: 实测观测与生命周期事件
        CER-->>BR: ECP 投递 Monitor 压缩编年史与 Watcher 裁决
    end
```

复现路径：`./xr-harness verify && ./xr-harness configure --config var/site.json && ./xr-harness install --config var/site.json && ./xr-harness doctor --config var/site.json`；无真机可先接 `mock` RAP 适配器；RoboDojo 评测入口位于 `deploy/robodojo/README.md`，VLA 推理可接 `WALL X` 公开 MaaS API。

## 实验与评测

- **RoboDojo（42 双臂任务 / 252 回合，Agent Track）**：
  - `GPT-6-Astra`：四维均分 **75.5**（69.3% 成功率；Memory 97.2%），显著领先官方 agent（27.6 / 20.4%）与 uni-robot-agent（49.2 / 43.2%）。
  - `GPT-6.3-Astra`：**93.9 / 92.2%**（Memory 100.0%、Long-Horizon 95.8%）。
  - `DeepSeek-V4.1-Flash-1017`：29.8 / 22.0%；升级 `1214`：**45.9 / 37.7%**。
- **结果幻觉审计（500 轨迹 / 2,291 决策窗）**：更强模型只**转移**而非消除幻觉——GPT-6-Astra 61.8% 不可逆错误源于「把尝试当事件（32.0%）」或「无视矛盾反馈（29.8%）」，DeepSeek 1017 则偏重「粗略估计当事实（28.0%）」。
- **桌面真机冷启动（10 次，DeepSeek 1017）**：有 RAP 将 TTFA 从 513.3 s 降至 **154.7 s（3.3× 提速）**、Token 降 **63.5%**（3.09M→1.13M）、工具耗时降 **83.1%**、首动成功 9/10→**10/10**。
- **视觉压缩 Pareto（20 场双臂实跑）**：Monitor + 1 帧鲜读把 Brain Token 从 23,138 压至 **1,080 tok/min（-95.3%）**、系统总 Token 降 **79.7%**，F1 **71.0%**（0.0% FPR；纯本体 0.0% F1）。
- **快慢路由与生产遥测**：Routine TTFA 4.02→**2.13 s（1.88×）**，5/5 误派发由慢 Brain 热修复保持 100% 准确；110 场生产会话中 15.1%（8/53）在途竞态被围栏安全拦下，33 次人工接管 8/8 零重启恢复（让权中位 **690.5 ms**，p95 5.52 s）。

## 与其他工作对比

- 相比 **ROS 2 / MCP 桥**：RAP 在协议层内建「合约参考 + 绑定摘要 + 观测溯源 + 声明级 VLA 协商」，同时服务于慢速 VLM 与高频 VLA。
- 相比 [State World Models](paper-state-world-models.md)：两者都将「易错的模型推测」关进「确定性 Harness」里；前者面向回合制视频规则世界，XR-Harness 面向连续不可逆物理时间的真实机器人系统。

## 工程实践

- 上层 109.4k 行共享代码静态检查含 **0 条** 厂商/仿真 SDK import，实现严格 $O(M+N)$ 隔离。
- 203,691 次传感器读取中 95.22% 满足 100 ms 跨流偏斜界。
- 注意 `var/site.json` 存放本地凭据与配置，切勿提交入库；生产让权 p95 长尾（5.52 s）来自远端 VLA chunk 推理，本地可抢占取消是下一步优化点。

## 局限与风险

- 尚未汇报基于统一物理时间轴经验数据做下游 VLM/VLA 后训练与 RL 的实证增益（作者列为下一步工作）。
- 远端 VLA 推理下人工接管 p95 延迟可达 5.52 s，安全关键场景仍须保留独立硬件急停。
- 高级性能高度依赖强力闭源/云端基座模型（如 GPT-6.3-Astra vs DeepSeek 1017 差距仍超 60 pp）。

## 结论

**一句话总判：模型越强越需要 Harness——因为大模型只会改变物理幻觉的类型而不会消灭它；把本体发现、状态溯源、快速触发与原子围栏做成标准基础设施，才能同时吃下今天的能力与明天的经验数据。**

1. **协议级隔离换 3× 冷启动加速**：让 `Describe` 替代端口/SDK 盲探。
2. **「纯文字编年史 + 1 帧鲜读」最划算**：省 95% Brain Token 同时保住 0% FPR 与全程动态历史。
3. **快路由必须绑慢脑热修 + 原子围栏**：否则 Tricky 场景准确度会从 100% 跌至 62.5%。
4. **切勿把 API 返回或本体运动当任务成功**：纯本体校验 F1 实测为 0.0%。

## 关联页面

- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [智能体化操作策略](../methods/agentic-manipulation-policies.md)
- [编程智能体校验闭环](../methods/coding-agent-verification-loops.md)
- [操作任务](../tasks/manipulation.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [XR-Harness 论文全文归档（arXiv:2612.26417）](../../sources/papers/xr-harness-arxiv-2612-26417.md)
- [官方项目页归档](../../sources/sites/xr-harness.md)
- [官方开源仓归档（MIT）](../../sources/repos/xr-harness.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [XR-Harness arXiv 原文 v2](https://arxiv.org/abs/2612.26417)
- [XR-Harness GitHub 官方仓库](https://github.com/X-Square-Robot/xr-harness)
