---
type: entity
tags:
  - paper
  - vlm
  - failure-recovery
  - embodied-agent
  - robocasa
  - robotwin
  - mit
status: complete
updated: 2026-12-10
project_id: spotter
arxiv: "2609.36808"
project: https://zqc3117.github.io/Spotter/
code: https://github.com/zqc3117/Spotter
original:
  - ../../sources/papers/spotter_arxiv_2609_36808.md
related:
  - ../overview/hub-embodied-foundation-model.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
sources:
  - ../../sources/papers/spotter_arxiv_2609_36808.md
  - ../../sources/repos/spotter.md
summary: "Spotter（2026）：具身模型持续执行，并行的本地 screener 检测错误，仅在确认错误时由 VLM 修复；RoboCasa、RoboTwin 2.0 与真机均有提升，代码 MIT 并附权重链接。"
---

# Spotter（具身模型主导、VLM 反思的失败修复层）

## 一句话定义

**Spotter 让冻结的具身模型持续执行，由并行的轻量 screener 盯住每个动作块，只有确认错误时才让 VLM 修复并交还控制。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉语言模型，本文用于确认与修复错误 |
| screener | Screener（本页用语） | 本地轻量错误检测器，并行运行 |
| VLA | Vision-Language-Action | 具身模型一类，对应 π0.5 等基线 |
| BEST-OF-N | Best-of-N selection | 对照的重试选择策略（摘要用语） |

## 为什么重要

- 具身模型失败后很少能自我恢复，而 VLM 主导的串行规划会带来延迟与长段误差。
- 把 VLM 的职责缩小为「发现、修复、检查」，使本地开源 Qwen 也能工作，无需任务成功信号（据 README）。

## 流程总览

```mermaid
flowchart TD
    A["冻结的具身模型 π (System 1)<br/>输入图像 + 机器人状态 + 语言指令, 输出 H 步动作块 Ci"] --> B["持续执行下一块<br/>仅当领先检查不超过 K 块 (i − j ≤ K)"]
    A --> C["每块记录 zi: 相机画面 + 遥测<br/>送入本地筛查器"]
    C --> D["筛查器 S (本地 Qwen): 风险分 ri<br/>ri ≥ τ 或空夹爪证据或调用失败 则打标 (偏重召回)"]
    D --> E{"连续两次打标<br/>或空夹爪证据?"}
    E -- "否" --> B
    E -- "是" --> F["前沿 VLM 法官 J 判定 (异步, π 继续运行)<br/>输入: 近期块 + 回合历史; 看不到深度和成功信号"]
    F --> G{"裁决 v"}
    G -- "ok" --> B
    G -- "giveup" --> H["交还控制给 π"]
    G -- "intervene" --> I["给出诊断 δ、期望 e 与原语计划 p<br/>(Move to point / Lift / Rotate wrist / Set gripper / Retreat / Act ...)"]
    I --> J["执行器用深度把像素目标抬升到 3-D<br/>分段执行, 每段后法官看新图决定继续/已修复/放弃"]
    J --> K["Hand back: 交还控制, π 从修复后状态继续, 不回滚"]
    K --> L["下一监督窗口仅观察: 法官先判断期望是否成立<br/>成立则不再重复修复, 否则换一种修复方式"]
    L --> B
    H --> B
```

图依据：论文 §3.2 Spotter（Parallel supervision / Screening, repair, and reflection）/ Fig.3 / 式(1)-(3) / Table 2

## 方法与机制

- **具身模型（System 1）：** 持续执行，常规路径不等待 VLM。
- **screener：** 并行检测每个动作块是否出错。
- **VLM（System 2）：** 只在确认错误后介入，用短的原语计划修复并检查结果，然后交还控制。

## 源码运行时序图

基于官方仓 [`zqc3117/Spotter`](https://github.com/zqc3117/Spotter)（核对提交 `7870559`）入口 `spotter.sh`、`recovery_explore/judge_driver_v7.sh`、`recovery_explore/cli/{harness.py,screen_window.py,rex.py}` 与 `rpc/policy_server_pi05.py` 整理：

```mermaid
sequenceDiagram
    participant CLI as spotter.sh -> judge_driver_v7.sh
    participant Policy as rpc/policy_server_pi05.py (System 1)
    participant Env as recovery_explore/env_service*.py
    participant Scr as cli/screen_window.py & screener.py (Qwen)
    participant Judge as cli/rex.py & gpt6_call.py/qwen_call.py (System 2)

    CLI->>Env: 启动 RoboCasa / RoboTwin / RoboDojo 仿真服务
    loop 动作块闭环执行
        Env->>Policy: 发送当前图像+状态请求下一个动作块 Ci
        Policy-->>Env: 返回连续执行块并录制视觉与遥测窗口
        CLI->>Scr: 并行调用 screener.screen() 检查当前窗口 (fail-closed 策略)
        alt 连续两次打标或空夹爪告警
            CLI->>Judge: 启动 rex.py 异步诊断与生成原语修复计划 p
            Judge->>Env: 将像素目标抬升到 3D 并分段执行原语直至 ok / giveup 后交还控制
        end
    end
```

## 实验与评测

- RoboCasa：Cosmos Policy +5.6，π0.5 +7.5（以 GPT 作为 VLM）。
- RoboTwin 2.0 Hard：π0.5 47.2% → 57.0%。
- 真机：53% → 83%。
- 效率：Qwen 版本成功 episode 比单独执行多 13–16 秒，约比 VLM 主导基线少 70% 时间。

## 与其他工作对比

- 与 VLM 主导的串行代理相比，摘要称其在成功 episode 上延迟与调用次数更低。
- 与 best-of-N 重试相比，作者认为重试难以可靠选出成功动作（摘要的论点，未在本次核对全文实验）。

## 结论

本文的核心判断是：把 VLM 放在并行监督位置，只为确认的错误介入，比让它逐段规划更适合闭环机器人。

- 错误检测与修复可以解耦：轻量 screener 负责常规监控，VLM 负责少量修复。
- 效率提升来自「大多数 episode 不需要 VLM」，而非模型更强。
- 代码与部分权重已公开（MIT），但完整复现仍依赖 RoboCasa / RoboTwin 环境与大模型权重。

## 工程实践

- 代码：`zqc3117/Spotter`（MIT），核对提交 `7870559`，通过 `spotter.sh judge`（vLLM Qwen）、`spotter.sh policy` 与 `spotter.sh run` 分三终端协同拉起裁判、具身策略与评测车道；RoboCasa、RoboTwin 2.0 与 RoboDojo 均有独立服务入口。
- 权重：README 列出 `DAVIAN-Robotics/pi05-robocasa-H50`、`nvidia/Cosmos-Policy-RoboCasa-Predict2-2B`、`motus-robotics/pi0.5_robotwin2` 与 Qwen 裁判权重链接。
- 作者单位（论文首页）：Griffith University、清华大学 IIIS、MainCode、腾讯、复旦大学、同济大学。
- 本次已完成 `arXiv:2609.36808v2` PDF 全文及仓库核心入口源码核查，尚未在本地 GPU 集群实跑完整基准。

## 局限与风险

- 已完成 `arXiv:2609.36808v2` 全文 PDF 与官方源码 `zqc3117/Spotter@7870559` 核查；项目页在线预览仍受网络截断限制，实际部署依赖多卡 vLLM 与 RoboCasa/RoboTwin 外部环境；
- screener 采用 fail-closed 策略保证漏检不静默，但误检率升高时会频繁触发 System 2 诊断调用。

## 关联页面

- [具身大模型分类学选型闭环](../overview/hub-embodied-foundation-model.md) — 具身模型与 VLM 分工的选型背景
- [VLA 方法](../methods/vla.md) — Spotter 所包裹的具身模型类别

- [机器人智能体执行框架](../methods/robot-agent-harness.md)：对照执行反馈和错误恢复。

## 参考来源

- [Spotter 论文归档](../../sources/papers/spotter_arxiv_2609_36808.md)
- [Spotter 代码仓归档](../../sources/repos/spotter.md)
- [arXiv PDF（v2）](https://arxiv.org/pdf/2609.36808)：已通读全文（含 §3 并行监督机制、Table 1–4 与原语修复设置）并核对 [`zqc3117/Spotter@7870559`](https://github.com/zqc3117/Spotter) 源码入口

## 推荐继续阅读

- [arXiv 2609.36808](https://arxiv.org/abs/2609.36808)
- [项目页](https://zqc3117.github.io/Spotter/)
- [代码仓](https://github.com/zqc3117/Spotter)
