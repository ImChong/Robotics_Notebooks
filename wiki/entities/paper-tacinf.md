---
type: entity
tags: [paper, tactile-sensing, contact-rich, manipulation, benchmark, vla, sim2real]
status: complete
project_id: tacinf
arxiv: "2611.29240"
project: "https://tacinf.github.io/"
code: "https://github.com/xiangixn/Taco"
updated: 2026-12-11
original:
  - ../../sources/papers/tacinf_arxiv_2611_29240.md
sources:
  - ../../sources/papers/tacinf_arxiv_2611_29240.md
related:
  - paper-touchhub.md
  - ../concepts/tactile-sensing.md
  - ../concepts/visuo-tactile-fusion.md
  - ../concepts/contact-rich-manipulation.md
  - ../methods/vla.md
  - ../methods/tactile-impedance-control.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
summary: "Tacinf 用统一触觉、动作与力接口连接 Tabero 仿真、VTLA 后训练、Tacumi 手持示教及 Taco 配对 Sim2Real 评测，区分任务成功、目标力和测量力。"
---

# Tacinf：机器人操作的统一触觉基础设施（Tacinf: A Unified Tactile Infrastructure for Robot Manipulation）

Qiwei Wu、Xiangyu Chen、Xin Xiang、Rui Zhang 等；NVIDIA、香港科技大学（广州）、剑桥大学。2026-11-22，[arXiv:2611.29240v1](https://arxiv.org/abs/2611.29240v1)。

## 一句话定义

Tacinf 将视触觉观测、语言和目标力纳入统一接口：策略同时预测末端动作与双指目标力，低层反馈根据实测力修正末端位置或夹爪开度。

## 英文缩写速查

| 缩写 | 英文全称 | 文中含义 |
|---|---|---|
| VTLA | Vision-Tactile-Language-Action | 视觉、触觉、语言输入与动作、力目标输出 |
| TCP | Tool Center Point | 统一双指力的工具坐标系 |
| UMI | Universal Manipulation Interface | 无机械臂手持示范；Tacumi 加入主动手感和触觉 |
| AG | Average Grip Force | 平均夹持力代理量，分别记录目标和测量 |
| MMRV | Mean Maximum Rank Violation | 配对评测排名偏差指标，不是力误差 |

## 为什么重要

同样成功放入篮子，可能是轻夹，也可能挤坏物体。数据、训练和部署对齐抓手、时间、坐标后，才能区分策略没预测出合适的力与执行端没追上预测的力。

## 核心原理与方法

```mermaid
flowchart LR
  A["Tabero：仿真重放与分级力度标签"] --> D["统一观测、动作与时间接口"]
  B["Tacumi：手持示范扩展位置与接近路径"] --> D
  C["真机遥操作：传感与执行器观测"] --> D
  D --> P["VTLA 后训练：预测动作和双指力"]
  P --> E["Taco：同一任务配对评测"]
  E --> S["对齐仿真"]
  E --> R["真机力位闭环"]
  S --> M["分开报告成功、命令力与反馈力"]
  R --> M
```

- **Tabero（仿真）**：在 Isaac Lab 重建任务并对齐 TCP 与控制接口，再重放已有示范，记录同步 RGB-D、触觉图、标记点和力。调节夹爪伺服参数得到不同力度；MG／MA 等峰值指标取最高 5% 观测的平均，而非单帧最大值。
- **VTLA（学习／控制）**：以 OpenPI 的 π₀／π₀.₅ 为骨架，比较触觉图、标记位移（TCN）和双指力（MLP）输入适配器；监督 7 个位姿／开度相关分量与 6 个双指力分量。低层把夹紧误差映射到夹爪开度、外力误差映射到末端位置。两点接触近似不建模绕抓握轴的力矩。
- **Tacumi（采集）**：手持端与真机用同型夹爪，Quest 跟踪末端，腕部相机、Xense 和电机记录观测；主动扳机提供负载反馈。共同主机时间戳不能保证物理采样同时，须校验延迟和手眼标定。
- **Taco（对齐评测）**：重建工作区及对齐传感、动作接口，让同一策略在仿真和 xArm7 工位接受同样任务与语言条件；真机触觉用于校准，但未用于论文中仿真单源微调的策略优化。

## 工程实践

[源码的真机客户端](https://github.com/xiangixn/Taco/blob/e721ee7d6ae5be4f5316a22c7935393547032379/benchmarks/openpi/realworld/openpi_inference_client_realworld.py) 调用[并行运行循环](https://github.com/xiangixn/Taco/blob/e721ee7d6ae5be4f5316a22c7935393547032379/benchmarks/openpi/realworld/runtime.py)，请求 [T2-VLA 策略服务](https://github.com/NathanWu7/T2-VLA/blob/53495aded6bf2c476a02ad39847234252c2faa1e/scripts/serve_policy.py)。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant S as 相机、触觉与本体状态
  participant C as Taco 真机客户端
  participant P as T2-VLA WebSocket 服务
  participant R as xArm 与夹爪
  loop 持续观测更新与执行
    S-->>C: 按第三视角图像时间对齐观测
    C->>P: 提交观测与语言提示
    P-->>C: 返回动作块和力目标
    Note over C: 异步入队、按时间采样，按配置启用反馈补偿
    C->>R: 下发位姿与夹爪命令
    R-->>S: 更新状态和触觉读数
  end
```

论文报告基础动作及触觉闭环 20 Hz，推理约 150–200 ms；公开客户端另有 100 Hz 插值发送路径，不能视作触觉闭环或模型推理频率。先确认标定、力坐标、动作表示与检查点配置；本文未运行 GPU 仿真、权重或真机。

## 评测与对比

| 论文结果 | 不应混淆 |
|---|---|
| 表 4 中，仅用仿真微调的 Force D+FS（π₀）真实 Mean SR 98.3%，对齐仿真 99.0% | 三项任务各轻／紧两档；不是陌生物体随机化实验，真机信号仍参与校准。 |
| 八个策略的配对成功率 r=0.998，MMRV=0.010；去掉两条零成功基线后 r=0.961（§4.6） | 成功率排序相近不代表每个力值都吻合，也不证明新场景会复制结果。 |
| 四个高成功率策略在三个任务的仿真与真机中，实测 AG 均满足紧夹高于轻夹（表 5） | 指令排序正确不等于精确追踪目标力；表 4 比较预测力与遥操标签。 |
| 同时随机位置与物体时，遥操单源 20%，遥操＋仿真＋手持 1:5:1 达 60%（表 6） | 数据覆盖与规模均变化，不是等数据量因果对照；只随机位置时最佳配方是遥操＋手持。 |

## 局限与风险

实验限于所列任务与单臂部署，没有证明双臂或大规模训练通用性。此处 **Taco** 是 Tacinf 的配对评测模块，不是另外两篇同名触觉论文。

## 结论

Tacinf 的价值是沿同一套接口检查策略目标、实际接触力和任务结果。仿真可用于筛选策略，仍需用目标工位的实测力与成功率验收。

## 关联页面

- [TouchHub](paper-touchhub.md)：把人类手套读数映射到目标机器人手的原生触觉通道，与基础设施接口工作互补。

- [触觉传感](../concepts/tactile-sensing.md)：理解 Xense 指尖输入与力测量的边界。
- [视触觉融合](../concepts/visuo-tactile-fusion.md)：比较触觉图、标记点与双指力。
- [接触丰富操作](../concepts/contact-rich-manipulation.md)：把任务完成与接触质量分别验收。
- [视觉语言动作模型](../methods/vla.md)：对照 VTLA 在常规动作输出上增加目标力监督的做法。
- [基于触觉反馈的阻抗控制](../methods/tactile-impedance-control.md)：对照把触觉用于执行层闭环的设计；不将 TacInf 的位置补偿等同于在线调整阻抗参数。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照第三层策略任务成功率与第四层 sim↔real 配对校准（Taco 的 MMRV 与实测力排序检验）。

## 参考来源

- [论文全文和附录](https://arxiv.org/html/2611.29240v1)；[项目主页和资源](https://tacinf.github.io/)
- [源码版本、权重、数据与核对范围](../../sources/papers/tacinf_arxiv_2611_29240.md)

## 推荐继续阅读

先对照图 4 的模型输出和反馈，再并排看表 4–6：分别确认任务能否完成、实测力是否保留指令顺序、混合数据能否泛化。
