---
type: entity
project_id: s2ctrl
arxiv: "2612.45130"
project: https://chujie-wang.github.io/S2Ctrl/
code: https://github.com/Chujie-Wang/S2Ctrl
tags: [paper, vla, speculative-steering, asynchronous, manipulation, counterfactual]
status: complete
updated: 2026-12-30
summary: "S²Ctrl 让冻结 VLM 在冻结 VLA 执行期间异步计算视觉锚点，CTSA 在当前时刻估计干预收益和损害。LIBERO-Pro 8000配对 +3.31pp，减少盲目干预，真机待验证。"
original: ../../sources/papers/s2ctrl_arxiv_2612_45130.md
sources:
  - ../../sources/papers/s2ctrl_arxiv_2612_45130.md
related:
  - ../methods/action-chunking.md
  - ../methods/robot-agent-harness.md
  - ./paper-pi05-open-world-vla.md
---

# S²Ctrl：非阻塞 VLA 推测式干预

[论文](https://arxiv.org/abs/2612.45130) · [项目页](https://chujie-wang.github.io/S2Ctrl/) · [代码与 CTSA 权重](https://github.com/Chujie-Wang/S2Ctrl)

## 一句话定义

冻结 VLA 按自身节奏控制机器人，较慢 VLM 预先猜测可能有用的目标与放置锚点；到实际控制时刻，轻量模块用当前观测及动作意图判断是否应该干预。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 视觉语言模型 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| CTSA | Cross-Temporal Semantic Alignment | 跨时间语义对齐 |
| SR | Success Rate | 任务成功率 |
| CRN | Common Random Numbers | 配对实验共享随机数 |

## 为什么重要

异步计算减少等待，但早先观察到的偏差可能已被策略纠正；不经判断套用旧纠正，反而打断本来会成功的动作。利用配对反事实学习何时保持原策略，比只追求更多干预更有效。

## 核心机制

1. 单次初始512×512 RGB，Qwen3.8-27B（或9B）生成目标/目的地0–1000框、支撑类型、抓取 rim/center。利用标定相机射线与支撑高度平面求3D锚点。没有锚点时 VLA 继续；每5步决策时使用就绪锚点。锚点年龄从初始观测计算，不从结果到达时刻算。
2. 复用 π0.5 当前 PaliGemma 16×16 feature grid，额外采样目标、目的地与当前动作未来10cm的投影位置，并编码主视角、腕视角、语言及 action expert 特征。六个2048维视觉/指令 token、一个1024维动作特征、41维几何/夹爪/状态/年龄/相似度与 CLS 拼为9 token，隐宽192、2层4头、FFN576；比较 CLS 与目标/策略意图 hidden差，并拼41维输入为425维 head。
3. 每个候选干预学习反事实效用 U=救回概率−破坏概率；以原策略及同初态干预终态差（−1/0/+1）监督效用和独立 rescue/harm head，并回归两个3D锚点残差。仅训练1,713,122参数；训练1522/校准529例来自 LIBERO-90 不重叠13/4场景、396 episodes/2051 examples（1546干预配对+505继续），45 epochs、AdamW。不是训练VLA或VLM。
4. 优先顺序目标重定向→抓取恢复→目的地重定向。前两项同时经过效用、救回和风险阈值；搬运目的地通过几何规则，不经过统一学得风险校验。抓取前目标误差时矫正平面锚点（每轴±2cm）；空抓依据连续夹爪间隙；搬运按目标方向和停滞判定。有限步数笛卡尔控制后恢复原策略的新观测重规划。

```mermaid
flowchart LR
  I["初始图像与指令"] --> G["异步 VLM 锚点"]
  O["当前观测"] --> P["冻结 VLA 动作块"]
  P --> C["CTSA 当前特征 / 候选效用"]
  G --> C
  C -->|拒绝或未就绪| E["原动作执行"]
  C -->|接受| A["有界笛卡尔干预"]
  A --> O
  E --> O
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant E as eval_s2ctrl
  participant C as controller.run_episode
  participant A as AsyncGroundingClient
  participant P as Frozen pi0.5
  E->>C: paired state and noise
  C->>A: launch initial frame query
  loop rollout
    C->>A: is_ready nonblocking
    C->>P: predict_chunk
    opt anchor available and trigger eligible
      C->>P: extract_tokens
      C->>C: _evaluate_ctsa / geometry gate
    end
    C->>C: original action or bounded correction
  end
  C-->>E: outcome / events / VLM timing
```

## 评测与对比

40 tasks × 50初态 × 5设置，10,000配对（同初态、对应步共享噪声），大规模主试验使用预计算锚点 step15（20Hz逻辑时钟0.75s）释放，非全量实时推理。

| 设置 | Direct | S²Ctrl | 差（pp） |
|---|---:|---:|---:|
| Position | 42.85% | 50.65% | +7.80 |
| Task | 47.15% | 53.65% | +6.50 |
| Object | 73.85% | 72.60% | −1.25 |
| Language | 86.15% | 86.35% | +0.20 |
| Standard | 88.55% | 88.30% | −0.25 |
| 四扰动平均 | 62.50% | 65.81% | +3.31 |

位姿/任务4000对+7.15pp，50/50 reset cohorts胜；全部10000对67.71→70.31%，+260净成功（502救回/242破坏全部结果翻转；仅干预例330/85，差异含无干预模拟不确定性）。标准集仅14/2000干预，p=0.597。Object shift 损失主要来自上游颜色换位误定位。

2000消融对：Direct67.55%，无CTSA63.85%（111救回/197损害），CTSA70.90%（75/19）。损害减少178/197=90.4%；干预438→157次，条件损害率45.0→12.1%。目的地规则单独70.25%、全CTSA70.90%，总差未达统计显著（p=.275），Task子集+7.5pp显著；不能称所有操作都需学习门控。Oracle3D降低损害19→5却整体70.65%低于原70.90%。

240配对同步/异步试验，156 eligible；A800双卡TP2 BF16 VLM：

| VLM | 推理中位(s) | step30前到达 | SR | 每回合耗时 |
|---|---:|---:|---:|---:|
| Direct | — | — | 47.08% | — |
| Live 27B | 3.44 | 7.69% | 50.00% | 16.6s |
| Live 9B | 1.57 | 100% | 52.92% | 15.3s |
| Shared 27B | 11.12 | 2.56% | 49.17% | — |

9B控制路径平均VLM等待0.010ms，27B 0.023ms，最大0.060/0.105ms，不包含模型推理或其他环节。更小模型可能因早到抓取前阶段而胜；个别错定位时大模型胜。800对预计算延迟扫0–5s最后仍49.25%对44.13%，但早期目标矫正35→2（step15→60），晚到更多用于目的地。

## 工程实践

- 代码固定的受限 Cartesian action 输出7维，xyz残差按0.05缩放并剪裁，夹爪值位于第7维。不是本体高频伺服的直接扭矩。5步20Hz是250ms决策窗口。CTSA中位调用3.09ms/摊销每物理任务步0.12ms，不能认为纯VLA也无延迟。
- 权重6,873,213 bytes，经内存下载SHA256和git blob核对；加载入口 torch.load(weights_only=True)；公开训练、采集、eval、两后端和标定配置。未发布所有任务原始配对JSONL或训练anchors，需要基于官方模拟器和模型生成。12 Python AST、4 shell语法、原始 camera 投影3/3、任务过滤1、McNemar五项共9项CPU断言通过；未运行torch或仿真。原始汇总脚本只按共同cell_id计数，需另外校验完整配对；n>1000不一致对采用连续性修正的正态近似。
- 保留冻结底座、相同预算，先比较按候选计算的 P(rescue)−P(harm)，再测成功率/损害/触发时间。 与 ContrastFlow 不同，本项目是显式有界技能控制权交接，不是流空间速度引导。

## 局限与风险

当前单次初始 grounding 仅开放 pick-and-place，长时多阶段、关节物体内部、推等任务保持原VLA；动态场景会使锚点过时，几何平面与相机假设不一定适配真机。学得损害概率不构成物理安全证明。代码和 CTSA 开源 MIT，需独立准备 RLinf/LeRobot/视觉模型与仿真环境；原版真机验证仍在准备，展示为仿真。没有独立闭环复现。

## 论文结论

提前计算候选与执行时才决定是否介入相结合，主要通过避免不必要干预来保存已有技能；在相同步数预算下，以及时性与正确定位共同衡量 VLM 的大小选择。

## 关联页面

- [动作分块](../methods/action-chunking.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [π0.5](./paper-pi05-open-world-vla.md)
- [VLA 纵深路线](../../roadmap/depth-vla.md)

## 参考来源

- [论文及固定源码与权重核查](../../sources/papers/s2ctrl_arxiv_2612_45130.md)

## 推荐继续阅读

- [原文附录 A–C](https://arxiv.org/pdf/2612.45130v1#page=13)，复核配对翻转、控制阈值、时延与未完成的真机验证。
