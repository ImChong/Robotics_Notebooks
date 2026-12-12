---
type: entity
title: BootLoops：可核验的精确科学计算工具箱
tags: [ai-auto-research, scientific-computing, llm-agents, open-source]
status: complete
summary: "BootLoops 1.0 用科学计算工具、逐包验收测试和独立验证协议支持模型驱动的定量研究；固定 commit 归档通用 toolkit 与发布边界。"
updated: 2026-12-12
code: https://github.com/BootLoops-ai/bootloops
related:
  - ./claude-shaped-science.md
  - ../concepts/ai-auto-research.md
  - ./sciencediscovery.md
original:
  - ../../sources/repos/next500-20261212-0118-bootloops.md
sources:
  - ../../sources/repos/next500-20261212-0118-bootloops.md
  - ../../sources/repos/bootloops.md
  - ../../sources/sites/anthropic-claude-shaped-science.md
---

# BootLoops：可核验的精确科学计算工具箱

**BootLoops 1.0** 是 Matthew D. Schwartz 维护、模型无关的科学计算 harness：让代理调用有文档、误差口径和验收测试的工具，生成能独立检查的计算结果。

## 一句话定义

BootLoops 把科学计算工具的适用范围、验收测试与可保存的结果并列管理，便于独立复核计算过程。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LLM | Large Language Model | 读取工具指南、提出计划并调用工具的模型 |
| ODE | Ordinary Differential Equation | 工具中的常微分方程与解析延拓对象 |
| CLI | Command-Line Interface | 工具及自检的命令行入口 |
| GPL | GNU General Public License | 部分文件及外部引擎的独立许可 |

## 为什么重要

有更多有效数字不代表有误差保证；通过一个参考例不代表算法适用所有输入。BootLoops 把工具能力、验收标准与来源记录放在一起，适合作为可验证科研软件的工程参照，而不是直接替代机器人训练框架。

## 核心原理

核查版本固定为 **66b680ce742e654cfe86da4f072a69061fe182b1**。主仓含 49 个 tools 包、自有引擎、配方与资源准入工具。每包 GUIDE 声明用途与门禁；独立路线、未参与拟合的检查点、能被故意错误触发的控制测试，用来避免同一计算同时生成和“证明”自己的结果。

| 组件示例 | 职责 | 读者应看什么 |
|------------|------|---------------|
| baller | 球算术及精度纪律 | 包围区间如何传播、哪些环节受保证 |
| gatekeeper | 数据完整性与留出核验 | 拟合数据和验证数据是否隔离 |
| emitall | 报告数字从记录重新生成 | 文字中的数字是否对应可复跑记录 |
| longhand | 独立数值计算路线 | 与主算法的依赖是否真正不同 |
| run_selftests.py | 按 BATTERIES.json 调度各包测试 | PASS、REFUSED、FAIL 与缺失依赖 |

### 验证闭环

```mermaid
flowchart TD
  problem["问题、输入与工具 GUIDE"] --> plan["代理提出计划"]
  plan --> human["人批准范围与预算"]
  human --> compute["工具计算与保存记录"]
  compute --> verify["独立核验与控制测试"]
  verify -->|通过| report["可追溯报告"]
  verify -->|失败或条件不足| plan
```

这里描述推荐使用流程，不是主仓内置统一 agent 服务的运行架构。

## 工程实践

先读 [固定版本 README](https://github.com/BootLoops-ai/bootloops/blob/66b680ce742e654cfe86da4f072a69061fe182b1/README.md) 与工具 GUIDE；安装示例见 [来源归档](../../sources/repos/bootloops.md)。Python 3.12 为主，部分包依赖 Julia 和独立外部引擎。

```bash
# 在已安装依赖的固定版本仓库中运行
python3 run_selftests.py --par 8
# 仅核验指定包，避免直接启动所有重计算
python3 run_selftests.py mixalot eras
```

工具索引的四类状态必须区分：selftest 可冷启动核验；partial 只有部分腿可执行；smoke 仅示例/拒绝路径等检查；data-gated 缺数据时按设计拒绝。REFUSED 不是完整功能通过，缺引擎的 skip 也不能用于支持结果声明。

**对机器人软件的迁移建议：** 把“接触求解器输出”“离线辨识结果”“训练统计摘要”各自配上独立对照、失败控制和可重算数字记录。这是验证方法的迁移，不意味着物理积分工具能直接训练 PPO 或 VLA。

## 局限与风险

- **开放边界：** 主仓通用工具与自有引擎已发布；skills、JaCKandJill 和 Kira/Blade/AMFlow.cpp forks 在独立仓。逐问题代码在官网，本次未成功读取官网，不能保证所有文章成果都能从此 commit 复现。
- **许可不统一：** 主体 MIT、文字/图 CC BY 4.0；部分文件与外部引擎仍有各自 GPL 等许可。
- **输入可能执行代码：** 第三方 JSON/YAML/pickle 等不能当作无害数据；验收证书不是沙箱，先审查或隔离运行。
- **不是 Anthropic 官方产品：** 由 Schwartz 维护；在线模型、外部数据、引擎和算力另行配置。
- **未实跑上游工具：** 本次核查公开源码文档和入口，不声称验证了所有计算包，也不将其用于真实机器人安全认证。

## 源码运行时序图

入口：`python3 run_selftests.py --par 8`（在仓库根目录运行；仓库未包含的数据会使对应包以 REFUSED 退出）

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户 shell
    participant M as run_selftests.py main()
    participant C as classes()
    participant T as tools/README.md 索引
    participant R as run_pkg(pkg, cls, timeout)
    participant J as Julia Pkg.instantiate
    participant S as 包 battery 子进程
    participant O as selftest_results.json

    U->>M: python3 run_selftests.py --par 8
    M->>C: 读取包类别表
    C->>T: 逐行正则匹配索引行，取得包名与验证类别
    T-->>C: 包名到类别（selftest / partial / smoke / data-gated）
    C-->>M: 类别表
    M->>M: 待测包列表（selftest 优先，其余按名排序）
    alt --par 大于 1
        M->>R: ThreadPoolExecutor.map(one) 并发执行
    else 串行
        M->>R: 逐包执行 one(pkg)
    end
    Note over R: MANIFEST 在导入时已由 tools/BATTERIES.json 载入，此处取包的 cmd 与 cwd
    alt 包目录下存在 Project.toml
        R->>J: julia --project=. 执行 Pkg.instantiate（JULIA_LOCK 串行）
    end
    R->>S: Popen(cmd, shell=True, start_new_session=True)，PYTHONPATH 指向 tools 与包目录
    S-->>R: 返回码 rc 与输出尾部
    alt rc 等于 0
        R-->>M: PASS
    else data-gated 且 rc 等于 4 且输出末行是拒绝原因
        R-->>M: REFUSED (by design)
    else 其它情况
        R-->>M: FAIL，或 entry-not-found（仅用法错误）
    end
    M-->>U: 逐包打印状态行与超时提示
    M->>O: json.dump(results, indent=1)
    M-->>U: 按类别与状态计数；存在 FAIL 或 no-manifest-entry 则 exit 1
```

图依据：BootLoops-ai/bootloops@95dfb72，实际读过的文件：`README.md`、`run_selftests.py`（全文）、`tools/BATTERIES.json`（前段条目，确认 cmd/cwd 结构）、`tools/README.md`（索引行格式与验证类别）。未运行代码。

## 关联页面

- [Claude-shaped science](./claude-shaped-science.md)：选题与领域专家分工。
- [AI Auto-Research](../concepts/ai-auto-research.md)：科研自动化生命周期。
- [ScienceDiscovery](./sciencediscovery.md)：带沙箱与来源治理的科研工作台，与工具箱定位不同。
- [Coding Agent 验证闭环 / Evidence-Based Verification Loops for Coding Agents](../methods/coding-agent-verification-loops.md)：参考独立数值验证路线、控制测试与可重算记录组成的可核验科学计算门禁闭环。
- [Agent Tool-use Interface · 智能体工具调用接口](../methods/agent-tool-use-interface.md)：对照以逐包 GUIDE 文档、误差口径与自检清单规范代理调用科学计算工具的接口设计。

## 参考来源

- [固定原文核对](../../sources/repos/next500-20261212-0118-bootloops.md)：自测汇总分开记录 FAIL 与数据门禁 REFUSED；某包按预期拒绝并不导致整体非零退出，因此绿色汇总不能代替逐包验证。

- [BootLoops 固定版本仓库归档](../../sources/repos/bootloops.md)
- [客座研究文章归档](../../sources/sites/anthropic-claude-shaped-science.md)
- 源码核对（2026-11-02）：BootLoops-ai/bootloops@95dfb72，读过 README.md、run_selftests.py、tools/BATTERIES.json、tools/README.md；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [固定版本工具索引](https://github.com/BootLoops-ai/bootloops/blob/66b680ce742e654cfe86da4f072a69061fe182b1/tools/README.md)
- [安装与验证说明](https://github.com/BootLoops-ai/bootloops/blob/66b680ce742e654cfe86da4f072a69061fe182b1/INSTALL.md)
