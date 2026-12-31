---
type: entity
project_id: instant-rua
tags: [paper, robot-use-agent, manipulation, memory, xpeng, thu, pku]
status: complete
updated: 2026-12-31
arxiv: "2612.46283"
project: https://chenkangjie1123.github.io/Instant-RUA/
code: https://github.com/chenkangjie1123/Instant-RUA
summary: "Instant-RUA 将成功工具程序跨回合复用，分别对齐局部接触目标，在迁移失败时让冻结的 Fast-RUA 继续规划；减少而非加速单次模型调用。"
original:
  - ../../sources/papers/instant-rua.md
sources:
  - ../../sources/papers/instant-rua.md
  - ../../sources/repos/instant-rua.md
  - ../../sources/sites/instant-rua.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-agent-harness.md
  - ../tasks/manipulation.md
  - ./paper-fast-rua.md
---

# Instant-RUA：少推理的技能与程序复用｜Less Reasoning through Skill and Program Reuse

## 一句话定义

让机器人把已经做成功的事情编译成可复用程序；在新场景里修正接触点，只有不能复用或局部修复失败才请语言模型重新规划。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过工具和反馈操作机器人 |
| RGB-D | Red Green Blue and Depth | 颜色与度量深度用于接触对齐 |
| LLM | Large Language Model | 需要重新推理时的冻结规划器 |
| PRO | LIBERO-PRO | 机器人操作泛化测试变体 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 小鹏汽车、中国科学院大学、清华大学、香港中文大学、北京大学 |
| 作者 | Kangjie Chen、Xiangyu Li（共同一作）、Boyi Sun 等，Boyang Wang 通讯 |
| 原文 | arXiv v1，2026-12-29 |

## 为什么重要

比起只加速每次推理，直接复用任务决策能减少请求次数。但旧路径不必然适合新布局，尤其抓取与释放物体分别移动、或接触后新障碍导致执行预算不足时。

## 核心机制

- 将已执行的成功工具调用（含恢复动作）编译为动作、腕姿、夹爪开闭、等待的程序，以开闭前位置或推的首末低位目标推断接触锚点。
- 相同归一化指令检索；相机图像与标定 RGB-D 俯视网格的局部特征匹配。每处独立估计平面位移，将附近 waypoint 按空间距离和调用顺序分配给对应接触，高度与腕姿保持原值，远端过渡不移动。
- Prepared 用手写几何技能优先或固定程序库、128 棵 ExtraTrees 预测效用（成功减步数和时间惩罚）；Online 空库开始，根据视觉匹配复用，仅把环境验证成功且可编译的执行追加；两者均不更新模型权重。
- 监测可达性、运动误差和夹持；修复失败回到 Fast-RUA，从当前场景及剩余步数继续，并非恢复初态。

```mermaid
flowchart LR
  A["指令与 RGB-D"] --> B["技能检查或程序检索"]
  M["成功程序与接触锚点"] --> B
  B --> C["逐接触定位和平面偏移"]
  C --> D["候选评分与局部执行"]
  D --> E["反馈与环境成功判定"]
  E -->|修复失败| F["冻结 Fast-RUA 继续"]
  B -->|无有效程序| F
  F --> E
  E -->|在线模式且成功| M
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as instant_rua.evaluate
  participant P as controller.Prepared 或 Online
  participant M as prepared.run 或 Memory.choose
  participant R as repair.execute 与 Robot
  participant F as rua_harness Episode
  E->>P: 从相同初态进入回合
  P->>M: 选择技能或对齐成功程序
  M->>R: 执行迁移计划
  R-->>P: 局部反馈与剩余预算
  alt 未结束且允许回退
    P->>F: 当前状态与反馈继续
  end
  P-->>E: 回合记录及终局判定
  E->>M: Online 成功后追加
```

参见固定提交 [67a51b1](https://github.com/chenkangjie1123/Instant-RUA/tree/67a51b1c951dba5ac00d8b87d90d994565028d15) 的 evaluate.py、controller.py、memory.py、repair.py；公开 CPU 指标复算不等于独立仿真复现。

## 实验与评测

| 口径 | Fast-RUA* | Instant-RUA |
| --- | ---: | ---: |
| Prepared 六套 368 次成功 | 304 | 353 |
| 301 共同成功平均墙钟秒数 | 55.16 | 6.53 |
| 全尝试秒数/成功（含失败） | 131.58 | 21.11 |
| Online 144 次成功 | 138 | 137 |
| 137 共同成功平均秒数（含首访） | 48.00 | 12.96 |
| Online 全尝试秒数/成功 | 53.68 | 19.18 |

* 基线 Fast-RUA* 开启 DFlash2、回合内 prefix caching。共同成功墙钟加速 8.44× / 3.70×，含失败成本分别 6.23× / 2.80×。无模型调用的281共同成功平均 16.39×，需要调用的20对仅1.09×。预制库采集9.39 worker-hours 未计主表。95%任务聚类区间支持总体改进，确认集118/128 vs113/128的成功差区间跨0。早先评估布局的影响另有敏感性分析。

## 对比

Fast-RUA 的推理加速优化的是每次模型请求；Instant-RUA 则通过成功程序与几何技能减少请求频次。在线复用与预制库的初始化条件不同，不能直接据两者加速比归因于单一模块。

## 结论

该方法适合重复出现且可由几何接触重新对齐的任务，收益主要来自减少重复推理。

- 把共同成功速度、全尝试成本和离线建库成本分开报。
- 先用空库首次访问与后续访问分组衡量记忆收益。
- 记录局部迁移失败后剩余预算，别用盲目复用阻碍恢复。
- 检查释放后稳定成功；224个LIBERO家族样本要求末0.5秒持续满足时仍为201对187，而非210次首达。

## 工程实践

先运行官方记录复算，按共同成功与全部尝试分别统计；再复现实物位置变化和局部预算耗尽的回合。

## 局限与风险

仅仿真；有任务专用几何先验、深度及仿真机器人掩码；平面平移不能覆盖任意三维旋转与新增障碍。外部套件144次启动用的是技能和恢复而非程序库。同一预留无库36次双方30成功。代码/记录 Apache-2.0，LIBERO运行需外部 Fast-RUA/SAM3；未公开独立新模型权重。其他四主套件提供记录而非完整 live 适配器。

## 参考来源

- [论文归档](../../sources/papers/instant-rua.md)
- [源码及指标复算](../../sources/repos/instant-rua.md)
- [项目页](../../sources/sites/instant-rua.md)

## 关联页面

- [Agentic Manipulation](../methods/agentic-manipulation-policies.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [操作任务](../tasks/manipulation.md)
- [Fast-RUA](paper-fast-rua.md)
- [Agentic Robotics 纵深](../../roadmap/depth-agentic-robotics.md)

## 推荐继续阅读

- [原文](https://arxiv.org/abs/2612.46283) · [官方代码](https://github.com/chenkangjie1123/Instant-RUA)
