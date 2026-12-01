---
type: entity
project_id: alv
tags: [paper, humanoid, unitree-g1, whole-body-control, vla, tsinghua, pku, galbot]
status: complete
updated: 2026-12-01
arxiv: "2611.37854"
project: https://galaxygeneralrobotics.github.io/alv/
code: https://github.com/GalaxyGeneralRobotics/ALV
original:
  - ../../sources/papers/alv_arxiv_2611_37854.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
  - ./paper-reactivebfm.md
  - ./paper-humanoidarena.md
sources:
  - ../../sources/papers/alv_arxiv_2611_37854.md
  - ../../sources/sites/alv.md
  - ../../sources/repos/alv.md
summary: "先用跟踪器执行验证的全身运动学习动作词表，再加语言闭环重规划，最后用视觉遥操作数据后训练。"
---

# ALV：由动作到语言再到视觉的人形全身控制

*ALV: Advancing Whole-Body Intelligence in Reverse, from Action to Language to Vision*

## 一句话定义

先用跟踪器执行验证的全身运动学习动作词表，再加语言闭环重规划，最后用视觉遥操作数据后训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RVQ | Residual Vector Quantization | 以残差逐级离散化动作 |
| DiT | Diffusion Transformer | 此处用 flow matching 预测动作 latent |
| VLA | Vision-Language-Action | 在视觉阶段将动作先验迁移到具身控制 |
| MPJPE | Mean Per-Joint Position Error | 逐关节位置误差，不能替代任务成功率 |

## 为什么重要

全身运动看起来合理不等于机器人能稳定跟踪，视觉语言动作同时配对的全身示范也昂贵。ALV 把可执行性作为收集和编码训练信号的前置约束。

## 核心信息

| 项目 | 内容 |
|---|---|
| 英文标题 | ALV: Advancing Whole-Body Intelligence in Reverse, from Action to Language to Vision |
| 作者 | Zhuo Cao、Yingsheng Zhang、Zekun Qi、Xuchuan Chen、Zekai Li、Dairu Liu、Ruixi Yu、Luyang Niu、He Wang、Li Yi。前三位贡献相同、署名顺序随机决定；He Wang、Li Yi 为通讯作者。 |
| 机构 | 清华大学、北京大学、银河通用 |
| 原文 | [arXiv:2611.37854 v1](https://arxiv.org/abs/2611.37854v1) / [PDF](https://arxiv.org/pdf/2611.37854v1) / [HTML](https://arxiv.org/html/2611.37854v1) |
| 官方入口 | [项目页](https://galaxygeneralrobotics.github.io/alv/) / [公开代码 b0b34b1](https://github.com/GalaxyGeneralRobotics/ALV/tree/b0b34b19facd1275bef50e32c227d5a4751f6c03) |
| 首次提交 | 2026-11-27 |

## 核心原理

1. **动作：先验证再编码（§3.2）：** 候选动作重定向后以冻结的全身跟踪器在仿真执行，仅保留稳定且跟踪误差合格的实际轨迹；作者报告共 2,530 小时自采运动。根、下身、上身、接触四流经 RVQ 和共享解码器。
2. **语言：动作流式改写（§3.3）：** 冻结 Qwen3-VL 的文本通路并训练 DiT 流策略，以当前指令、本体观察和已承诺动作作为条件。每 7 行可重规划 40 行窗口，保留 12 行前缀；3 行前视解码，连续更新约束为规划延迟加前视不超过前缀。
3. **视觉：迁移后训练（§3.4、附录 B.4/C.6）：** 继承语言阶段生成主干；接头腕相机、本体状态和指令，学习目标机器人原生 20 步动作块。原文做了仿真与 G1 实验，但这些 Vision 后训练和权重不在已核实源码开放范围内。

## 流程总览

```mermaid
flowchart TD
  A["候选人类运动"] --> B["重定向 + 冻结跟踪器核验"]
  B --> C["稳定的实际轨迹 → 四流 RVQ 动作词表"]
  C --> D["DiT 流策略：指令、本体状态、承诺前缀"]
  D --> E["滚动生成未来段并解码给跟踪器"]
  E -->|本体反馈| D
  D --> F["迁移生成主干"]
  F --> G["头腕视觉与遥操作后训练"]
  G --> H["目标机器人原生动作块"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor U as 调用方
  participant L as checkpoint.load_policy
  participant S as realtime.Streamer
  participant G as generate.sample_window
  participant D as codec.worker
  U->>L: 加载 ALV-L-S 权重与配置
  U->>S: 注入码本与归一化器并设置指令
  U->>S: request 当前位置和可选本体状态
  S->>S: 从当前计划切出已承诺前缀
  S->>G: 文本条件、前缀、状态与窗口参数
  G-->>S: 新生成的后缀码
  S-->>U: 拼合窗口码与保留行数
  U->>D: 将导出的码、根锚点送入解码工具
  D-->>U: 解码后的机器人动作轨迹文件
```

## 实验与评测

| 协议 | 作者结果 | 读数边界 |
|---|---|---|
| Noitom 编码→解码→跟踪 | MPJPE 12.08 mm；直接跟踪参考 12.01 mm | 有界前视变体 12.78 mm，解码前视 240 ms，不是总控制延迟 |
| SwitchBench 实际跟踪动作，切换后 0.56–4 秒 | 周期 ALV-L 26.6% → ALV-L-S 40.0%；中断 35.8% → 48.8% | 规则成功率，不等于任意指令都能响应 |
| HumanoidArena 七项仿真、逐任务训练 | 同骨干随机初始化 62.4% → ALV 79.0% | +16.7 个百分点按论文报告，非全榜第一；SIMPLE 全四难度 165/360 → 239/360 |
| G1 四项家务、5 次/项 | 扔垃圾 4/5、拉椅子 4/5、拉窗帘 5/5、取衣物 2/5 | 11.1 小时自采遥操作后训练；真机样本小，不能解释成新家庭零样本泛化 |

## 与其他工作对比

与 [ReactiveBFM](./paper-reactivebfm.md) 都重视在线重规划；ALV 额外显式先构建经过执行筛选的离散动作词表，并检验其作为视觉动作头初始化的收益。

## 结论

先用跟踪器执行验证的全身运动学习动作词表，再加语言闭环重规划，最后用视觉遥操作数据后训练。

- 动作表示先用闭环执行来验收，再讨论重建精度。
- 分别报告切换调度与转场后训练的收益；缓冲至少覆盖规划和解码延迟。
- 把同数据随机初始化对照与外部排行榜、仿真与真机指标分开。

## 工程实践

官方仓库分 Action tokenizer 与 Language 训练环境，使用 Python 3.12 和 CUDA；核对主干哈希、码本与 codec 匹配。上图只描述已公开的流式产码和独立解码，不包含未发布 Vision 或专用真机控制接口。

## 局限与风险

部分开放；官方 README 列出语言阶段权重版本，但项目页和已核对的 GitHub Releases 未提供可验证的 ALV 权重下载。第三方 Qwen 骨干不等于 ALV 权重。主要对照包含逐任务策略、特定跟踪器和内部训练数据，真机每任务仅五次。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [移动操作](../tasks/loco-manipulation.md)
- [ReactiveBFM](./paper-reactivebfm.md)
- [HumanoidArena](./paper-humanoidarena.md)
- [相关纵深路线](../../roadmap/depth-vla.md)

## 推荐继续阅读

- [官方项目页](https://galaxygeneralrobotics.github.io/alv/)

## 参考来源

- [论文 v1 归档](../../sources/papers/alv_arxiv_2611_37854.md)
- [官方项目页归档](../../sources/sites/alv.md)
- [官方源码归档](../../sources/repos/alv.md)
