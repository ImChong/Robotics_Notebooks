---
type: entity
project_id: psi-01
arxiv: "2612.06431"
project: https://psi-lab.ai/Psi01/
code: https://github.com/physical-superintelligence-lab/Psi01-ImgWM
status: complete
updated: 2026-12-09
tags: [paper, humanoid, vla, world-model, loco-manipulation, unitree-g1]
summary: "Ψ0.1 用带时间条件的未来头视图引导 VLA，分离子任务、图像预测、动作块生成与 SONIC 全身执行。"
original:
  - ../../sources/papers/psi_01_arxiv_2612_06431.md
sources:
  - ../../sources/papers/psi_01_arxiv_2612_06431.md
  - ../../sources/repos/psi-01-imgwm.md
related:
  - ./paper-loco-manip-161-156-psi0.md
  - ./paper-we-dream.md
  - ./nvidia-sonic.md
  - ../tasks/loco-manipulation.md
  - ../methods/action-chunking.md
---

# Ψ0.1：面向长程移动操作的可引导人形 VLA | Ψ0.1: A Steerable Humanoid VLA Model for Long-Horizon Loco-Manipulation

## 一句话定义

Ψ0.1 用生成的短期未来图像告诉人形机器人下一段要朝哪走、抓什么或摆到哪里，再由 VLA 与 SONIC 把方向落实为全身动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 根据图像、指令及状态生成动作 |
| VLM | Vision-Language Model | 提供跨图像和指令的条件特征 |
| DiT | Diffusion Transformer | 本文动作专家的结构基础 |
| RTC | Real-Time Chunking | 异步生成新的动作块，保留已承诺前缀 |
| PnP | Pick-and-Place | 抓取并放置，不同任务用不同目标和布局 |

## 为什么重要

普通 [Ψ0](paper-loco-manip-161-156-psi0.md) 主要从当下图像和指令判断如何移动。显式预测视图能传递一个更具体的路径方向，也可能把图像错误传给动作规划。与训练联合但部署可省略未来视频的 [WE-Dream](paper-we-dream.md) 不同，Ψ0.1 部署时保留独立且低频的图像预测器，服务于[移动操作](../tasks/loco-manipulation.md)。

## 核心原理

1. **子任务判定。** 根据当前头视图、全局指令及已执行历史，决定是否从当前子任务切到下一项。
2. **预测短期视图。** Cosmos3-Nano 生成塔按子任务和时间差生成稀疏片段、选未来图；时间信息同时进入文本与帧率／位置编码。部署请求的是约 2.4 秒后的头视图，不是任务完成图，也不是实时渲染的全程视频。
3. **动作规划。** Qwen3-VL-2B 预训练看当前图、指令和未来图，预测相隔 1–4 秒的可变长动作序列。随后冻结 VLM，以约 100 小时转换后的全身数据训练流匹配动作专家，再做任务微调。运行时动作专家固定输出 30 步块；可变长是预训练监督。
4. **控制与异步。** 每步接收 45 维关节状态，生成 80 维动作（14 手 + 64 身体 token + 2 颈），[SONIC](nvidia-sonic.md)将身体 token 转换成 29 个身体关节目标。通过[实时分块](../methods/action-chunking.md)和重叠约束同时执行旧块和计算新块。

```mermaid
flowchart LR
   O["头视图、指令及历史"] --> S["子任务继续或切换"]
   S --> W["时距条件图像预测"]
   O --> W
   O --> P["规划器读取当前与未来图像"]
   W --> P
   P --> R["RTC 生成与拼接动作块"]
   R --> B["SONIC 身体控制、手与颈目标"]
   B --> O
```

## 评测与对比

| 证据 | 论文口径 |
|---|---|
| 七项真机任务 | 两类取放加五项家庭例程。取放每种域内设置 10 次，每种新物体或新目的地设置 6 次；成功要求全阶段无协助。 |
| 五项连续例程 | 每方法 10 趟，Ψ0.1 无任何协助完成 3/10；例程进度 84.8%，下一名 Cosmos3 为 72.2%。进度计算可以在人工恢复到失败阶段终点后继续，但被帮助的阶段不计分。 |
| 提前从任务 2 切至任务 5 | 用 1 条该过渡示范再微调 2,000 步，Ψ0.1 只微调规划器；不是零样本。评估要求实现下一任务的第一个里程碑。 |
| 未来图像消融 | 保持 Ψ0 VLM，在桌面／全身取放中加未来图，使 3/20→11/20、4/20→9/20；这是表 1 的同架构消融，不是完整模型主结果。 |

## 工程实践

论文 G1 配双 Dex3-1、TWIST2 颈部与 ZED Mini，部署双 RTX 5090：一张跑规划器与子任务预测，一张跑图像模型。前者的子任务查询约每秒一次，后者约每 0.8 秒更新目标图；表 2 最短生成约 298 ms，实机日志中位约 0.31 秒。该时间为未来图生成，不是动作块、控制频率或全链路延迟。预测器或子任务出错时，规划器可能忠实地执行错误目标。

## 源码运行时序图

以下是已发布的 **ImgWM 图像服务**，并非整机控制循环。

```mermaid
sequenceDiagram
    autonumber
    participant C as 图像服务调用者
    participant S as WmServer
    participant G as Generator
    participant M as Cosmos3-Nano
    C->>S: POST /wm，头相机 JPEG、子任务、未来时距
    S->>S: 检查就绪并构造提示、时间参数与请求指纹
    S->>G: 在模型线程调用 generate
    G->>M: 组装条件批次并扩散生成稀疏片段
    M-->>G: 解码片段，裁回相机内容区域
    G-->>S: 返回图像序列，选末帧编码为 JPEG
    S-->>C: 目标图、时距、请求 ID 与耗时
```

截至 2026-12-09，已核实 [Psi01-ImgWM 实现](../../sources/repos/psi-01-imgwm.md)、模型和数据文件入口。项目站 Code 按钮仍是占位；同名 Psi01 仓只托管站点，数据卡所指的 Psi0 版本说明路径返回 404。**图像预测服务已发布，完整 Ψ0.1 规划／真机整合入口未核实。** 做了静态语法核查，未加载资产或推理。

## 局限与风险

五分钟是这套家庭任务例程的时长，不是任意五分钟任务可自主完成。附录对失败阶段的人工恢复只为继续评分，不是系统自主恢复。实验主要在一种 G1 配置和给定室内布置；跨本体复用、在线故障恢复和工业长期稳定性需要单独验证。

## 结论

显式未来视图能使 VLA 在熟悉技能的新布局里更可引导，但代价是增加一个会犯错的生成模块；关键是把任务引导、无协助完成和运行延迟分别验证。

- 比较时锁定目标图时距、刷新频率、任务数据与模型版本。
- 按无协助完成、里程碑进度和过渡成功分开记录。
- 要复现先核对检查点、数据和运行入口分别是否发布，再验证 SONIC 及外设动作接口。

## 参考来源

- [原文、项目与公开资产归档](../../sources/papers/psi_01_arxiv_2612_06431.md)
- [ImgWM 源码及运行入口归档](../../sources/repos/psi-01-imgwm.md)

## 关联页面

- [Ψ0 原论文](paper-loco-manip-161-156-psi0.md)
- [WE-Dream](paper-we-dream.md)
- [SONIC](nvidia-sonic.md)
- [移动操作](../tasks/loco-manipulation.md)
- [动作分块](../methods/action-chunking.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [作者项目页与真机演示](https://psi-lab.ai/Psi01/)
- [arXiv 全文与附录](https://arxiv.org/html/2612.06431v1)
