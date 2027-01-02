---
type: entity
project_id: goodrua
arxiv: "2612.44628"
tags: [paper, robot-use-agent, post-training, reinforcement-learning, grpo, xjtu, cuhk]
status: complete
updated: 2027-01-01
summary: "GoodRUA 用布局四桶动态配额和失败态纠错蒸馏提高 GRPO 有效混合组产出，200更新中累计有效率17.87%→51.02%，在线步时2.42倍加速。"
sources:
  - ../../sources/papers/goodrua-arxiv-2612-44628.md
original:
  - ../../sources/papers/goodrua-arxiv-2612-44628.md
related:
  - ../methods/grpo.md
  - ../methods/dagger.md
  - ../concepts/robot-use-agent.md
  - ./paper-fast-rua.md
  - ./paper-phycoder.md
---

# GoodRUA：高效 Robot-Use Agent 在线后训练

[论文](https://arxiv.org/abs/2612.44628) · [作者提交 HF 论文页](https://huggingface.co/papers/2612.44628)

## 一句话定义

不改 RUA 工具接口而改变在线后训练数据获取：把更多仿真 rollout 分给有成有败的布局，失败冷启动用同观测教师纠错，组内共享视觉扰动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 多轮视觉和代码调用闭环 |
| GRPO | Group Relative Policy Optimization | 组内奖励标准化的策略优化 |
| SFT | Supervised Fine-Tuning | 强化学习前的监督初始化 |
| RL | Reinforcement Learning | 在线仿真闭环奖励训练 |

## 为什么重要

对于二值任务终止奖励，所有 rollout 都成功或都失败的组没有相对优势，单靠事后丢弃导致后训练越成熟越浪费。对长任务则无法产生首个自主成功轨迹，必须同时解决覆盖和冷启动。若每条轨迹独立且成功概率为p，混合概率是 1-p^G-(1-p)^G（G=8、p=0.5 时99.22%，p=0.125/0.875时65.64%），不是说实际最近胜数可靠估计真实p。

| 项目 | 内容 |
|---|---|
| 作者 | Jianlei Chang、Weiyu Guo、Xiangyu Xu |
| 机构 | 西安交通大学、AI² Robotics、香港中文大学 |
| 模型 | Fast-RUA-27B-SFT（Qwen3.8-27B） |
| 开放状态 | 论文全文已公开；截至2027-01-01 未找到独立官方源码、权重或项目页 |

## 核心原理

```mermaid
flowchart TD
    A["最新学生组胜数"] --> B["四桶动态配额与冷却"]
    B --> C["同布局8条自主 rollout"]
    C --> D["全组结果先更新桶"]
    D --> B
    C --> E["零方差过滤与混合 GRPO"]
    C --> F["失败或偏离状态"]
    F --> G["同视觉与工具教师纠错"]
    G --> H["回放核验 仅监督纠错动作"]
    E --> I["GRPO 加有门控的监督损失"]
    H --> I
    I --> C
```

- 四桶按最近自主学生成功数1–6、7、8或未采样、0区分，配额8:4:7:1；有冷却5更新步和2步最大松弛，按成本2×剩余冷却+跨桶代价择优；每任务每调度批次最多3组。近20更新步有效组少的任务及布局优先，未采样保留覆盖，先统计后过滤。
- 教师只用和学生相同的可见多视角 RGB 与工具反馈，在失败/偏离处介入并仅保留经回放验证的纠正轨迹。掩码覆盖教师介入后的action token，辅助交叉熵按0.05/0.025/0.02系数衰减；不把教师成功算入自主在线GRPO组。
- 同布局组共享亮度/对比/弱噪声/模糊参数，缓存增强图供优化重复读取；不让组内奖励差混入不同视觉难度，也不重新采样图像导致行为与更新概率不一致。

## 工程实践

无可运行官方实现；源码运行时序图不适用。可先用二值合成组验证混合率公式，不把合成测试当成论文复现。工程上固定验证布局与解码设置，记录所有调度组（含全赢全输）、筛出有效组、rollout wait 和更新时长；教师纠错回放单独计成本。学生组和教师纠错、测试必须分离。

## 实验与评测

40个LIBERO任务、1600训练布局/400不重叠验证，PRO160和Plus280回合，匹配同一SFT、硬件、lr=1e-6，G=8每组、B=8有效组每更新、200步。实验都是仿真作者报告。

| 方法 | LIBERO | PRO | Plus | 有效组累计率 | 等待/步 | 训练步时 |
|---|---:|---:|---:|---:|---:|---:|
| Fast-RUA | 92% | 84.38% | 83.93% | 17.87% | 463.37s | 567.24s |
| GoodRUA | 98.50% | 88.12% | 86.79% | 51.02% | 137.68s | 233.98s |

达92%验证6.28小时对31.36小时；有效组采集3.37倍、平均在线更新2.42倍；Fast缺第190步日志，计时按匹配199步报告。去多样性排序后PRO降至82.50%，去跨桶fallback 1–120步有效率37.54%；无纠错接管/早覆盖时底层抽屉0/512自主在线成功，完整方案step149首次突破后验证9/10。11扰动维度8提升，另3各降2.5pp（不称所有扰动全面领先）。

## 结论

有效训练信号的调度和探索冷启动是不同瓶颈，GoodRUA结合两者并控制视觉噪声。
- 对RUA后训练先量化有效混合组/全部组，再决定是否扩算力。
- 用验证不重叠布局和任务覆盖防止只学少数高收益布局。
- 单独计教师纠错数据收集及反传成本；2.42倍是在线平均更新时间，不是完整端到端训练总成本。
- 仿真任务表现和真机安全/成功必须独立验收。

## 与其他工作对比

GoodRUA 与 Fast-RUA 从相同的监督微调检查点出发，使用相同硬件和每步有效组配额。评估布局采样的效率时，分别看混合组产出率、组等待时间和在线更新总耗时。纠错蒸馏的收益则看失败状态的覆盖及抽屉任务消融。

## 局限与风险

未报告真机实验；训练保留的教师轨迹数量、一次性生成成本与更广泛任务的外推不宜仅从速度指标推断。没有独立公开实现，无法确认运行可复现性。理论混合概率需条件独立，实际并行轨迹相关性或策略漂移可能改变产出。

## 关联页面

- [GRPO](../methods/grpo.md)、[DAgger](../methods/dagger.md)
- [Robot-Use Agent](../concepts/robot-use-agent.md)
- [Fast-RUA](./paper-fast-rua.md) · [Phycoder](./paper-phycoder.md)
- [Agentic Robotics Stage 4](../../roadmap/depth-agentic-robotics.md)

## 推荐继续阅读

- [GoodRUA 全文](https://arxiv.org/html/2612.44628v1)
- [Fast-RUA 原论文](https://arxiv.org/abs/2612.06021)

## 参考来源

- [论文通读归档](../../sources/papers/goodrua-arxiv-2612-44628.md)
