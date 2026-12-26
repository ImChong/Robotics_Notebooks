---
type: entity
project_id: aurorua
arxiv: "2612.31345"
project: https://auro-rua.github.io/
code: https://github.com/ruili3/auro-rua
weights: https://huggingface.co/ruili3/AuroRUA-27B
status: complete
updated: 2026-12-24
tags: [paper, robotics, ntu, ace-robotics]
summary: "把失败回放到真正出错的那一轮，用审查提示引导重试，再用去掉提示的成功轨迹微调。"
original:
  - ../../sources/papers/aurorua-arxiv-2612-31345.md
sources:
  - ../../sources/papers/aurorua-arxiv-2612-31345.md
  - ../../sources/sites/aurorua-project.md
  - ../../sources/repos/auro-rua.md
  - ../../sources/models/aurorua-27b.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-planning-feedback.md
---

# AuroRUA：从失败回合续跑训练机器人使用代理 / AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning

## 一句话定义

把失败回放到真正出错的那一轮，用审查提示引导重试，再用去掉提示的成功轨迹微调。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过工具观察和执行机器人任务 |
| ReF²T | Reflective Fine-Tuning | 由审查代理引导失败回合续跑 |
| IK | Inverse Kinematics | 将目标末端位姿映射到可用关节解 |

## 为什么重要

难任务从初始状态盲采样时，有价值的纠错轨迹很少；在仿真保存上下文和状态，能集中采样潜在纠错点。

## 核心信息

| 维度 | 信息 |
| --- | --- |
| 机构 | 南洋理工大学 S-Lab、ACE Robotics |
| 作者 | Rui Li、Zexin He、Chengkai Jin、Zhi Hou、Xingang Pan |
| 版本 | [arXiv:2612.31345v1](https://arxiv.org/abs/2612.31345v1) |
| 项目主页 | [官方页面](https://auro-rua.github.io/) |

## 核心原理

感知提供直接像素查询、区域探测和 SAM 3/Contact-GraspNet 等备选路径；执行可选脚本工具或 π0.5。先让教师用多种工具生成示范，部分回合做随机工具丢弃。审查代理用仿真状态、采样画面、文本轨迹定位根因回合，恢复快照，每次失败续跑 3 次。过滤包含特权、未来细节或精确动作的反思，仅收成功的重试；反思文字用于采样而不进入微调输入。

### 流程总览

```mermaid
flowchart TD
  A["教师示范训练初始代理"]
  A --> B["收集失败回合"]
  B --> C["审查定位出错轮次"]
  C --> D["恢复快照并提示重试"]
  D --> E["筛选成功回放并去提示微调"]
```

## 源码运行时序图

2026-12-22 发布的推理与评测实现（非训练代码）。

```mermaid
sequenceDiagram
  autonumber
  participant N as eval_node.sh
  participant E as eval.run / episode
  participant L as AgentLoop
  participant V as vLLM
  participant T as Toolkit
  participant S as Env server / tool services
  N->>V: serve_model.sh 启动模型副本
  N->>E: 启动服务并传入评测清单
  E->>S: 启动仿真进程，Socket RPC 握手
  E->>T: build_toolkit，reset 并记录初始状态
  E->>L: solve 静态提示和工具 schema
  loop 至 finish、无调用或预算耗尽
    L->>V: 完整历史文本和图像，chat completions
    V-->>L: 简短理由与结构化工具调用
    L->>T: execute_tool 参数还原与类型转换
    T->>S: 按工具执行观测、运动或感知服务
    S-->>T: 状态、图像或错误
    T-->>L: 工具文本与 PNG 图像
  end
  E->>T: 保存调用记录和视频
  E->>S: 关闭仿真
  E->>E: score 从 states.json 独立判断成功
```

`scripts/eval_node.sh` 将首张卡用于工具服务和仿真渲染，其余卡各运行一个模型副本；LIBERO-PRO 开启 π0.5，ManiSkill3 关闭 VLA。 `AgentLoop.solve` 不裁剪图像历史，实际代码支持逐一处理同轮多个 tool call，虽然论文训练协议描述每轮一个。工具异常以文本返回，不等同于机器人成功；`episode_success` 只读环境终止成功标志。

## 工程实践

在仿真保存决策前的场景快照、工具输入、实际回执和图像帧，便于重试同一失败点。实机缺深度时可改取同物体有效表面；IK 不可达时，论文使用不同姿态的备选工具而不是把原命令反复发给同一个求解器。真机版使用脚本动作与感知工具，没有调用 VLA 作为执行器。

上游公开配置：Qwen3.8-27B BF16，vLLM 0.19.0，98,304 token 上下文、每请求至多 64 张图，评测每回合 100 次 planner turn、7200 秒 planner timeout、单次生成上限 4096 tokens，默认关闭 thinking；ManiSkill3 另用 FP8 KV cache。模型卡测试硬件 80GB GPU；README 整节点评测至少两卡。依赖还包括独立 π0.5、SAM 3（需申请权重权限）及 Contact-GraspNet，不能把模型下载视为完整可离线运行环境。输出日志含 states.json、result.json、视频、机器人动作与完整工具轨迹。

训练设置：610 个仿真任务、GPT-6.1-Sol 教师约 2,800 条轨迹，GPT-6.2-Astra 默认审核代理；失败点三次重试并过滤后约 2,300 条成功轨迹，合并旧数据从基座重新微调。SFT 3 epochs、ReF²T 2 epochs，batch 16、初始学习率 1e-5（cosine 降至 0.3 倍）。纯仿真指代理的后训练数据，不是基座 VLM 或每个外部视觉模型均从零仿真训练。

## 评测与证据

LIBERO-PRO 四套件、Task/Position 均值 80.9%；ManiSkill3 以同 Franka 本体更换仿真和任务，39 变体各 10 种子为 53.8%。LIBERO-PRO 每设置 400 次，共 800 次，Task 78.8%、Position 83.0%；不使用评测任务经验，含经验的闭源 Harness VLA 为 82.4%，因此不是全表绝对第一。单 A800 每次仅一个请求、各自推理引擎与 reasoning budget：AuroRUA 3.1 秒（65 输出 tokens 中位数）、SenseNova-RoboRSI 18.1 秒（372）、PEAR 163.5 秒（644），分别约 5.8×、52.7×；直到收到完整工具调用，不含机械臂动作，并非末端闭环控制频率或统一 serving 设置的加速。

单臂 Piper 5 任务合计 17/25（5、4、3、2、3 次成功），每任务 5 次，人工按时间限制判定（4 项 10 分钟，收集四物品 30 分钟），双臂交接和提篮各 7/10。真机使用 D455 前置和 D435i 腕相机，无 VLA。

## 与训练基线对比

从同一个 SFT 初始模型出发，初始表现为 77.1%，盲采 GRPO 为 78.1%，去反思的失败重放为 78.3%，带反思的 ReF²T 为 80.9%。RFT 77.6% 使用相同数量自生成回合、从初始状态盲采。仅直接感知查询的 SFT 74.0%；两种失败重放差值用于衡量这组设置的反思提示贡献。第二轮 ReF²T 81.8%，默认其他结果用第一轮；约 2,200 条教师失败审核训练的 Qwen3.8-27B 审核器 80.8%，接近默认闭源审核器 80.9%。这不等于审核器的训练代码或权重已公开。

## 结论

优势是可针对错误根因采样并把纠错写入权重，而不是通用实时控制。

- 先把失败样本中的多源证据对齐，再决定从哪个回合重试。
- 看无反思重放与有反思重放的差值，而非只看跨论文排行。
- 单、双臂真机试次和仿真成绩分别报告。

## 局限与风险

续跑依赖可恢复的仿真快照与特权状态审查，不是在线真机训练。截至 2026-12-24，官网 Code 链已指向公开仓，Hugging Face 按钮实际指向论文页；官方仓与模型卡互链，27B 权重两份 safetensors、仿真 harness 和 LIBERO-PRO / ManiSkill3 评测公开（Apache-2.0），4B、SFT/ReF²T 训练数据、Piper 真机模型列为后续发布。未找到完整训练/审核脚本或 Piper runtime；尚未下载权重、运行 GPU 仿真或真机。静态测试不验证论文成功率。

## 关联页面

- [WEDex](paper-wedex.md) — 不同于训练后RUA，直接通用模型依赖手形、标定和当前观察。

- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [规划与反馈](../methods/agent-planning-feedback.md)
- [RSI 纵深 Stage 2](../../roadmap/depth-rsi.md)

## 参考来源

- [论文全文与读到的范围](../../sources/papers/aurorua-arxiv-2612-31345.md)
- [官网归档](../../sources/sites/aurorua-project.md)
- [源码入口与许可](../../sources/repos/auro-rua.md)
- [27B 模型卡与权重清单](../../sources/models/aurorua-27b.md)

## 推荐继续阅读

- [相关一手技术资源](https://github.com/ruili3/auro-rua#libero-pro-evaluation)
