---
type: entity
project_id: lumine2-2612-02332
tags: [paper, game-agent, visual-policy, imitation-learning, inference, memory, ntu, nus, sjtu, eth]
status: complete
updated: 2027-01-02
arxiv: "2612.02332"
summary: "Lumine 2 只用屏幕和键鼠持续操作游戏；用 SASH 管理近期动作与稀疏推理历史，并在作者指定条件下完成部分 AAA 主线。"
original: ../../sources/papers/lumine2-arxiv-2612-02332.md
sources:
  - ../../sources/papers/lumine2-arxiv-2612-02332.md
related:
  - ../methods/behavior-cloning.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/embodied-agent-benchmarking.md
official_repo: "https://github.com/LumineResearch/Lumine2"
institutions:
  - ntu
  - nus
  - sjtu
  - eth
  - university-of-bristol
  - singapore-management-university
authors:
  - "Weihao Tan"
  - "Zhiyuan Hu"
  - "Bairen Yi"
  - "Longtao Zheng"
  - "Yuze Ma"
  - "Wentao Zhang"
  - "Liyuan Tan"
  - "Rundong Wang"
  - "Huihui Li"
  - "Qi Xiong"
  - "Rui Huang"
  - "Hongnan Ma"
  - "Siyuan Li"
  - "Xinrun Wang"
  - "Bo An"
  - "Mengyue Yang"
  - "Yingtian Zou"
---

# Lumine 2：能完成长篇 AAA 游戏主线的开放通用智能体

**英文原题：** Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games

Weihao Tan 等，2026-12-01。[论文全文 v1](https://arxiv.org/html/2612.02332v1) · [项目主页](https://lumine2-ai.org/) · [官方代码](https://github.com/LumineResearch/Lumine2)。

> 署名核对（2027-01-02）：[arXiv:2612.02332v1 作者元数据](https://arxiv.org/abs/2612.02332v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

以屏幕像素为游戏观测、以键鼠指令为动作，在游戏持续运行时按需推理。近期画面支撑即时操作，稀疏的图像、思考和动作片段帮助保持数分钟尺度的目标。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| SASH | Sliding-And-Sawtooth Hybrid，滑动与锯齿式混合历史管理 |
| VLM | Vision-Language Model，视觉语言模型 |
| KV cache | 注意力键值缓存 |
| FP8 / BF16 | 论文分别用于评测权重和部分缓存的数值精度；部署配置并不都相同 |

## 为什么重要

长时闭环既要跟得上画面，又要记得上一段任务做到哪里。游戏的低成本回放让两种失败可分别观察：动作来不及执行，以及明明能操作却忘记被打断的任务。它们对机器人工程有参考价值，但不是物理部署验证。

## 核心机制

```mermaid
flowchart TD
    A["人类玩法：屏幕和键鼠轨迹"] --> B["Qwen3.5-9B 持续预训练：监督动作"]
    C["指令与推理标注"] --> B
    B --> D["第二阶段：监督动作和按需推理"]
    D --> E["实时模型策略"]
    F["游戏画面约 5 Hz"] --> G["SASH：近期动作与稀疏推理历史"]
    G --> E
    E --> H["约 30 Hz 键鼠动作时片"]
    H --> I["持续运行的游戏"]
    I --> F
```

- **训练不是在线打游戏拿奖励。** §5 是持续预训练与推理训练两阶段；以示范、指令及推理标注做监督，论文配方没有强化学习环节。超过 10,000 小时指训练所用玩法规模；公开的主要玩法集是 134 个游戏共 8,788 小时，不能将两者等同。
- **SASH 不是全天记忆。** 最多约 120 帧近期观察（24 秒），另留最多 15 个推理回合。普通控制回合保留近期历史，新推理可收进受保护的前缀并清理近期段，避免缓存顶满；这不保证在数小时后准确找回旧目标。
- **实时服务另测。** 论文以约 200 ms 为常规动作轮次预算；官方仓库记录单张 RTX 5090 D v2 与《原神》同卡时平均约 136 ms/动作轮次、峰值显存 14.1 GB。不是下面 23.7 小时通关运行的硬件配置，也不是所有轮次的延迟上界。

## 工程实践

下面按固定提交的 `client/lumine2_client/run.py`、`model/inference.py`、`model/action_protocol.py`（后两者在客户端包内）及 `server/sash/server.py` 绘制。图为源码静态核对，未执行键鼠或加载模型。

```mermaid
sequenceDiagram
    participant W as Windows 游戏窗口
    participant C as run_loop
    participant S as SASH 推理服务
    participant I as GameEnv 输入执行
    loop 持续交互
        C->>W: observe 抓取当下画面
        C->>S: infer_action 提交图像和指令
        S->>S: 读取历史并解码；按需归并推理片段
        S-->>C: 返回推理文本及动作输出
        C->>C: parse_output 解析；错误输出不入动作队列
        C->>I: 动作工作线程执行一批时间片
        I->>W: 检查前台窗口后发键鼠输入
        Note over C,I: 截屏推理和动作执行可重叠
    end
```

### 源码运行时序图

官方仓库 `LumineResearch/Lumine2` 提供基准运行与评测脚本 `client/lumine2_client/model/inference.py`、`client/lumine2_client/__main__.py` 与 `client/run.py`（检出入口符号 `RetryBackoff, error_details, infer_action`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as client/lumine2_client/model/inference.py
    participant HARN as client/lumine2_client/__main__.py
    participant AGT as client/run.py
    participant MET as cv2
    RUN->>HARN: Load benchmark manifest and task suite via error_details
    HARN->>AGT: Dispatch task observation and query RetryBackoff
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 评测与对比

| 游戏 | 作者实测 | 条件与范围 |
|---|---|---|
| 赛博朋克 2077 | 23.7 小时主线；43 项任务含 12 个支线，24 次死亡 | 公司员工出身、简单难度、The Devil 结局；代理自行读档恢复，不是无死亡或全成就 |
| 漫威蜘蛛侠 2 | 约 23 小时，33 项主线 | Friendly Neighbor 难度；含一次近 4 小时的误判等待 |
| 原神 / 魔兽世界 | 新账号 14.3 小时完成蒙德线 / 从 1 级升到 31 级 | 都不是完成全游戏 |
| 黑神话：悟空 | 「再战」模式 84/87 首领 | 常规难度，使用已集齐收集品、含终局装备的存档；非新档通关 |
| 影之刃零 / 泰拉瑞亚 | 23/42 首领 / 连续击败前 18/44 首领 | 前者通过模组跳过关卡、最高标准难度，部分操作有显式提示；后者为灾厄模组 Boss Rush，使用终局近战装备 |

§8 长时评测使用 RTX 3060 游戏端和远程 H100 推理端，采用自适应推理；与单卡 RTX 5090 D v2 同卡评测平均 136 ms/动作轮次（峰值显存 14.1 GB）属不同硬件对比口径。《赛博朋克 2077》本体属于见过且有推理监督的一组，区别于仅预训练游戏及未见游戏/资料片，不代表零样本通关。

## 结论

**长时闭环视觉策略需要把高频屏幕动作控制与低频稀疏推理历史分层管理。**

1. **用有限窗口区分瞬时操作与长程目标** — SASH 仅保留约 24 秒近期观测和最多 15 个推理回合，控住了长程运行的 KV cache 增长，但不保证数小时后零漂移回溯。
2. **分列短任务、单卡延迟与长时评测条件** — 见过的游戏、仅预训练游戏和未见游戏不可混报；单卡同机延迟测算也不同于远程 H100 长时通关配置。
3. **游戏读档与存档条件不能外推至物理机器人** — 模拟键鼠输入和可读档/改档评测缺少真实物理安全边界与不可逆后果。

## 局限与风险

正式操作接口是截图与键鼠，不等于每个评测都使用原版游戏和空白存档。不要把作者成功案例、统一重复试验成功率、和现实机器人安全能力混为一谈；论文第 9 节亦记录了长时目标漂移与重复探索等失效模式。

## 关联页面

- [行为克隆](../methods/behavior-cloning.md)：看动作教师来自哪里，区分监督训练和在线强化学习。
- [AI 模型服务与推理](../methods/ai-model-serving-inference.md)：实时系统应分报动作/推理轮次以及缓存、网络与并发开销。
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：分别记录起点、目标、人工辅助、环境改造和任务完成证据。

## 参考来源

- [一手资料归档及版本固定入口](../../sources/papers/lumine2-arxiv-2612-02332.md)。
- [官方模型卡](https://huggingface.co/LumineResearch/Lumine2) · [英文权重](https://huggingface.co/LumineResearch/Lumine2-EN) · [公开数据](https://huggingface.co/datasets/LumineResearch/Lumine2-data)。

## 推荐继续阅读

先看[§6](https://arxiv.org/html/2612.02332v1#S6) 的延迟与缓存，再看 [§8](https://arxiv.org/html/2612.02332v1#S8) 的长时评测条件和 [附录 B](https://arxiv.org/html/2612.02332v1#A2) 的系统剖析。
