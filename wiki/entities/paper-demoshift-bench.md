---
type: entity
project_id: demoshift-bench
arxiv: "2612.08887"
project: https://demoshift.github.io/
code: https://github.com/MYMY-young/DemoShift-Bench
tags: [paper, benchmark, manipulation]
status: complete
updated: 2026-12-09
summary: "DemoShift-Bench 将真实人类视频配对到 RoboTwin 2.0 仿真操作，通过五类受控变化分开测量任务达成和执行要求遵循。"
related:
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
original: ../../sources/papers/demoshift-bench.md
sources:
  - ../../sources/papers/demoshift-bench.md
---

# DemoShift-Bench：非精选示范下的机器人上下文学习评测｜Are In-Context Learning Robot Policies Ready Beyond Curated Demonstrations?

## 一句话定义

给策略看一段真实手部示范，再改变摄影视角或执行要求，检查机器人是否既完成了正确任务，又按要求完成。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| ICL | In-Context Learning | 不对当前目标任务再训练，直接使用示范作为上下文 |
| VLA | Vision-Language-Action | 视觉、语言到动作策略 |
| WAM | World Action Model | 将视频建模与动作生成结合的模型 |

## 为什么重要

在[模仿学习](../methods/imitation-learning.md)里，正确的终态并不能证明模型读懂了视频，也不能证明它用了示范中的抓法。对于[机器人操作](../tasks/manipulation.md)，把做成什么和怎么做分开验收，才能暴露错抓同类物体、未按要求重复或中途碰撞等问题。

## 核心机制与流程

基准选择七项 RoboTwin 2.0 留出任务，用真人桌面示范作为条件；相对参考回合分别改变视角、指令速度、干扰物、执行规格或图文冲突。除避碰所需的专用布局种子外，同任务各条件对齐初始场景种子。先判定官方任务目标；特定条件还要额外满足持续时间、恰好两次完成、干扰物未被接触或移位、仅指定手臂接触等约束。2×／0.5× 是**指令名**，接受阈值分别为不超过参考时间的 0.75 倍、不低于 1.5 倍。

```mermaid
flowchart LR
  A[真人示范视频与目标文字] --> B[固定初态并选择一个扰动条件]
  B --> C[策略闭环执行 RoboTwin 任务]
  C --> D{通过场景目标检查}
  D -->|否| E[失败]
  D -->|是| F{满足该条件的附加要求}
  F -->|否| E
  F -->|是| G[记为成功并按条件汇总]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant M as eval.py
    participant P as vlm_agent.py / zero_wam/server.py
    participant B as benchmark/tools/bench_env.py (RoboTwin)
    participant S as score.py
    M->>P: 为待测 (condition, task) 启动对应 VLM 或 WAM 策略服务端
    M->>B: 实例化 RoboTwin 仿真测试环境并执行多轮跨条件扰动交互
    B->>P: 请求下一步动作并与环境状态完成闭环推演
    B->>S: 汇总录制视频与成功率日志生成评测报告
```
上述时序依据 `MYMY-young/DemoShift-Bench` 仓库 `eval.py`、`benchmark/tools/bench_env.py`、`policies/` 与 `score.py`。

## 工程实践：源码运行时序图

下图对应 [公开提交](https://github.com/MYMY-young/DemoShift-Bench/tree/9946de4061aa5d379198e3852dd5bd3265545410) 的 Zero-WAM 入口；默认会使用 RoboTwin 和 Zero-WAM 上游代码及补丁，不能把此仓当成完整独立模拟器。

```mermaid
sequenceDiagram
  participant E as eval.py
  participant B as bench_env.py
  participant Z as Zero-WAM server
  participant R as Zero-WAM run.sh and RoboTwin
  participant S as score.py
  E->>B: 列出并筛选条件与任务
  opt 缓存不存在
    E->>E: make_latents.py 编码示范
  end
  E->>Z: 启动并等待就绪日志
  loop 每个条件和任务
    E->>R: 启动对应评测脚本
    R->>B: 取种子、示范集合、提示和场景配置
    R->>Z: RoboTwin 客户端请求动作
    Z-->>R: 返回动作给环境执行
    R->>R: 保存回合和日志
  end
  E->>Z: 关闭策略服务
  E->>S: 汇总结果目录
```

源码的单回合入口示例会启动策略服务并保存录像；项目说明默认安装约需 50 GB，且 NVIDIA 驱动须支持 CUDA 12.8。自定义策略实现 `reset` 读取视频和文字、`predict` 从图像与关节状态返回动作块；速度测试前需有基准成功回合。Astra / Opus 后端须自行接通模型 API。本次只做源码核对，未启动模型或仿真。

## 结果与局限

- 表 3 在三项 RoboCasa-DC 任务的消融中，UniSkill 去视频由 60.0% 降至 56.7%，去文字降至 16.7%；另设的 RoboTwin 三任务消融中，Zero-WAM 去视频由 55.0% 降至 15.0%。不是同一环境中的模型横比。
- 表 4 的七任务参考成功率：Zero-WAM 39.9%、WorldScape+Caption 36.2%、Astra 67.1%、Opus 68.6%；严格避碰条件分别 10.0%、1.0%、8.6%、12.9%。这些是仿真结果，真人是示范一侧，不是真机执行。
- 论文每任务每条件对 Zero-WAM、WorldScape+Caption、两种智能体分别采用 50、30、10 个种子；WorldScape+Caption 的视频先转成字幕，不评图文冲突。附录中的网络视频对照只有两项任务，且同时改变拍摄和物体因素，不能替代单变量条件。

## 对比与选型

与只在精选示范上汇报平均分的评测相比，这套基准把视角、速度和指令冲突分开。表 3 的去视频与去文字结果说明，仅看综合成功率不能判断策略是否实际利用了视频。

## 结论

若要验证机器人是不是真的跟随了视频，至少固定任务和复位布局、分别换视频与文字，并单报碰撞、重复次数等条件结果。

## 关联页面与推荐继续阅读

- [模仿学习](../methods/imitation-learning.md)
- [机器人操作](../tasks/manipulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [论文核对记录](../../sources/papers/demoshift-bench.md) · [作者项目](https://demoshift.github.io/) · [公开仓库](https://github.com/MYMY-young/DemoShift-Bench)
