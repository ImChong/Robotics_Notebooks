---
type: entity
project_id: roborookie
project: https://github.com/Elvin-yk/RoboRookie
code: https://github.com/Elvin-yk/RoboRookie
tags: [robotics, benchmark, manipulation, simulation]
status: complete
updated: 2026-12-14
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/manipulation.md
  - ../overview/hub-embodied-eval-benchmark.md
sources:
  - ../../sources/repos/roborookie.md
original:
  - ../../sources/repos/roborookie.md
summary: "在 Isaac Sim 的五项家庭操纵任务中评估主动搜索与自主停止，目标数量事前未知，也可以为零。"
---

# RoboRookie：未知目标数量的家庭搜索与操纵评测 | Benchmarking Embodied Manipulation in Realistic Hidden-State Search Tasks

## 一句话定义

RoboRookie 用五项家庭操纵仿真任务检查智能体能否找到隐藏目标、完成收集，并判断何时应该停止。项目没有训练或开发划分。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| SR | Success Rate | 世界状态满足条件，且智能体主动调用 `done()` 的比例 |
| RGB | Red, Green, Blue | 标准赛道仅提供主动取得的彩色相机画面 |
| VR | Virtual Reality | 仓库另外提供 Meta Quest 3S 遥操作入口，不是榜单的观测接口 |

## 为什么重要

在已知数量的任务里，数够就可以停；这里可能连一个目标都没有。评分把过早宣告完成与搜索后没有主动结束区分开，能暴露被自动停止机制掩盖的问题。

## 核心机制

标准赛道不提供目标数量或剩余进展。智能体主动取三路 RGB，通过末端位姿或关节命令执行原子动作，最后显式停止。五项任务共享同一提示和运行框架，不按任务 ID 路由。目标搜齐也不会自动判成功；外部预算仍可终止回合。

```mermaid
flowchart LR
    start["未知目标数，可为零"] --> observe["主动观测并检查藏处"]
    observe --> act["原子动作与收集"]
    act --> observe
    observe --> stop["智能体调用 done"]
    stop --> judge["独立验证终态"]
    act --> cap["外部预算用尽：未自主停止"]
```

## 实验与评测

官方标准榜单每个模型 60 回合（5 项任务 × 4 种子 × 3 次重复）。完整成功率计入空回合，找回比例仅对非空回合取平均；两者不应横向当作同一个分数。

| 模型（官方榜单命名） | 完整成功率 | 非空回合目标找回比例 |
| --- | ---: | ---: |
| GPT-6.3 Astra | 68.3% | 67.5% |
| DeepSeek-V4.1-Flash | 21.7% | 1.2% |
| Qwen4-35B-A3B | 3.3% | 2.0% |

诊断赛道分别增加深度查询，或公开目标数量和精确位姿。它们与标准 RGB 赛道不是同一信息条件；所有成绩均为维护者报告的仿真结果。

## 源码运行时序图

按[固定提交](https://github.com/Elvin-yk/RoboRookie/tree/bf63bde9474809155f25a501657532e1d0d91bd1)静态核对 `scripts/run_vlm_agent.py`、`roborookie/env_server.py`、`agent_env.py` 和 `verifier.py`。

```mermaid
sequenceDiagram
    autonumber
    participant C as VLM 评测客户端
    participant S as 环境 HTTP 服务
    participant E as RoboRookieAgentEnv
    participant V as BlackBoxVerifier
    C->>S: reset 获取指令和赛道
    loop 主动观测与控制
        C->>S: tool 请求
        S->>E: execute_tool
        E-->>S: 观测图像或动作结果
        S-->>C: 返回结果
    end
    opt 智能体决定主动停止
        C->>S: tool done
    end
    C->>S: finalize 请求
    S->>E: finalize_and_save
    E->>V: 检查终态和是否自主停止
    V-->>S: 成功、过早宣告或未停止
    S-->>C: 汇总并写入 summary.json
```

## 工程实践与局限

复现首先固定仓库版本、Isaac Sim 5.1、资产清单、赛道、种子、模型和预算；分别报告完整成功、空回合正确停止和非空目标找回比例。官方提供约 877 MB 资产包，代码 MIT 不代表资产统一采用 MIT。尚未见论文全文；本页未实跑，也无真机泛化证据。

## 结论

适合检验“从哪里搜”和“什么时候停”，不替代移动导航、真机接触鲁棒性或大规模任务泛化评测。

## 关联页面

- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [机器人操作任务](../tasks/manipulation.md)：把收集、终态验证和主动停止分开评测。
- [具身评测与基准纵深](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [官方 README、源码范围和资产卡归档](../../sources/repos/roborookie.md)
- [作者榜单与评测协议](https://github.com/Elvin-yk/RoboRookie/tree/bf63bde9474809155f25a501657532e1d0d91bd1#leaderboard)

## 推荐继续阅读

- [Harbor 评测协议](https://github.com/Elvin-yk/RoboRookie/blob/bf63bde9474809155f25a501657532e1d0d91bd1/docs/HARBOR_EVAL.md)
