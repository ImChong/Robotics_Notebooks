---
type: entity
project_id: we-dream
arxiv: "2612.10741"
project: https://yuewangwe.github.io/WE-Dream/
code: https://github.com/YueWangWE/WE-Dream
status: complete
updated: 2026-12-10
tags: [paper, wam, humanoid, loco-manipulation, egocentric-video, latent-action, flow-matching]
summary: "WE-Dream 用第一视角人类视频的潜动作预训练人形世界–动作模型，经 G1 示范后训练；路由注意力允许部署时只去噪动作。"
original:
  - ../../sources/papers/we_dream_arxiv_2612_10741.md
sources:
  - ../../sources/papers/we_dream_arxiv_2612_10741.md
  - ../../sources/repos/we-dream.md
related:
  - ../concepts/world-action-models.md
  - ../methods/action-chunking.md
  - ../tasks/loco-manipulation.md
  - ./nvidia-sonic.md
  - ./paper-notebook-dreamzero-world-action-models-are-zero-shot-poli.md
---

# WE-Dream：潜动作预训练与路由注意力的人形世界–动作模型 | WE-Dream: Generalizable Humanoid World-Action Models with Latent-Action Pretraining and Routed Attention

## 一句话定义

WE-Dream 把第一视角人类视频的局部变化转成潜动作监督，再用真机示范将其适配到 Unitree G1；训练保留未来视频预测，默认部署只生成下一块动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World-Action Model | 联合学习未来视觉与动作的模型 |
| LAM | Latent Action Model | 从相邻帧提取潜动作标签；不是机器人关节命令 |
| DiT | Diffusion Transformer | 共享的视觉与动作去噪骨干 |
| RTC | Real-Time Chunking | 异步重规划动作块，约束与旧动作重叠的前缀 |
| SR | Success Rate | 完成全部评分阶段的回合比例 |

## 核心信息

- **论文：** [arXiv:2612.10741v1](https://arxiv.org/abs/2612.10741v1)，2026-12-07 提交；Liang Heng、Boqian Li、Weiduo Yuan 等，WorldEngine AI 与南加州大学。
- **模型与设备：** 16B 参数；以 Wan2.1 I2V 初始化，在配 Dex3-1 双手、双自由度颈部和 ZED Mini 的 Unitree G1 上评测。
- **机器人数据：** 5.07 小时、9 类任务、53 个指令定义的子任务；同一策略覆盖移动、转身、下跪和取放。

## 为什么重要

[人形移动操作](../tasks/loco-manipulation.md)既要识别物体，也要协调身体；只用手部姿态当监督，未必保留为踩踏或下跪服务的全身信息。WE-Dream 还把两个工程问题拆开：用未来视频帮助训练，和部署时是否需要生成未来视频。这一点连接了[世界–动作模型](../concepts/world-action-models.md)与[动作分块](../methods/action-chunking.md)。

## 核心原理与流程

1. 冻结 LAM 从每对相邻自我中心视频帧得到 32 维目标；论文还比较 48 维手部位姿目标和无动作目标的视频预训练。潜动作只描述视觉变化中的运动线索，无需对齐到 G1 关节。
2. 共享骨干对视频和动作做流匹配。动作查询始终能读取既往的干净观测、当前状态和含噪动作；以概率 0.5 启用联合路由，才额外读取同一块的含噪未来视频。两种训练路由都保留视频预测。
3. 真机后训练将接口改为 45 维状态和 80 维动作：动作包含 14 维手部目标、2 维颈部目标和 64 维 SONIC 身体 token，后者由下层控制器解码。
4. 动作模式部署时仍对**真实观测**编码及更新 KV 缓存，但不去噪未来视频。默认预测 24 个动作、约每执行 12 个重规划一次；RTC 用旧块重叠段引导新块。

```mermaid
flowchart LR
    Human["第一视角人类视频"] --> Latent["冻结 LAM：相邻帧潜动作"]
    Human --> Joint["混合路由：视觉与动作流匹配"]
    Latent --> Joint
    Joint --> Adapt["9 类 G1 示范后训练"]
    Adapt --> Policy["仅动作去噪"]
    Obs["真机图像、状态与指令"] --> Policy
    Policy --> Queue["RTC：24 步预测，约 12 步重规划"]
    Queue --> Control["手颈目标与 SONIC 身体控制"]
    Control --> Obs
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant O as 相机与机器人状态
    participant C as RTC 客户端
    participant S as WebSocket 策略服务
    participant A as Wan 动作头
    participant W as SONIC 与颈部服务
    O->>C: 读取图像、关节和任务指令
    C->>S: 首次 infer，初始化动作块
    S->>A: lazy_joint_forward_rtc，建立视觉 KV
    A-->>C: 经服务返回动作块和缓存换窗标记
    loop 30 Hz 发布及异步重规划
        C->>W: 发布当前手部、身体 token 与颈部目标
        O->>C: 采样并缓存新的图像与状态
        C->>S: 到执行窗口时后台发送新观测和 RTC 参数
        S->>A: 刷新观测缓存，按旧动作约束去噪后缀
        A-->>S: 新动作块
        S-->>C: 缓存换窗预告和新块，客户端对齐后替换
    end
```

代码入口为 `scripts/serve/serve.sh rtc-fp8`、`g1_sonic_server_rtc.py` 与 `g1_sonic_client_rtc.py`。后端以 `lazy_joint_forward_rtc` 进入动作头的 stride1 路径；当推理未赶上旧块时，发布循环持位并记录告警。详见[固定版本源码归档](../../sources/repos/we-dream.md)。

## 评测与结果

| 真机设定 | WE-Dream-10k | 最佳外部对照 | 评测口径 |
|---|---:|---:|---|
| ID：9 类已见任务 | 90.0%（81/90） | Cosmos3 47.8%（43/90） | 每任务 10 次 |
| L1：位置、物体、背景变化 | 86.7%（52/60） | Cosmos3 35.0%（21/60） | 6 种变化，每种 10 次 |
| L2：已学技能的新组合 | 72.5%（29/40） | DreamZero 7.5%（3/40） | 4 种组合，每种 10 次；无额外训练 |

同规模约 2,000 小时的预训练比较中，潜动作较手部位姿的 ID/L1/L2 成功率高 20.0/33.3/40.0 个百分点；附录注明缺少手部跟踪的 Eva 样本会被手部方案剔除，不能写成逐样本完全相同。扩至约 10,000 小时后，开环归一化动作 MAE 相对只降 1.55%，而 ID 闭环成功率由 81.1% 升到 90.0%。

单独的路由消融从 Wan2.1 开始、不沿用人类视频预训练权重。同一个混合路由检查点在 ID 上，动作模式 40.0%，联合模式 38.9%；任务成功率评测的 RTC 配置不同，不能据此宣称统计等价。另做的同 RTX 5090、同量化与 DiT 调度的服务端计时为 260 ms 对 751 ms，约 2.9 倍。30 Hz 是动作流发布频率；论文报告 SONIC 的反馈环为 50 Hz；两者都不是每次模型推理耗时。

## 对比

| 对照维度 | WE-Dream（潜动作预训练 + 混合路由） | 对照基线 / 消融 | 论文实测差异 |
|---|---|---|---|
| **Unitree G1 真机闭环（10k 组）** | ID `90.0%`（81/90）；L1 `86.7%`（52/60）；L2 `72.5%`（29/40） | 最佳外部对照：ID/L1 Cosmos3 `47.8%` / `35.0%`；L2 DreamZero `7.5%`（3/40） | 9 类任务、6 种 L1 变化、4 种 L2 技能新组合 |
| **预训练监督（~2,000 小时）** | 32 维潜动作（LAM） | 48 维手部位姿监督 | ID/L1/L2 成功率高 `20.0` / `33.3` / `40.0` 个百分点（手部方案剔除无手部跟踪样本） |
| **推理路由（同混合路由检查点）** | 动作模式（仅去噪动作，保留观测 KV） | 联合模式（同时去噪未来视频） | ID 成功率 `40.0%` vs `38.9%`（RTC 配置不同）；RTX 5090 服务端耗时 `260 ms` vs `751 ms`（约 2.9×） |

## 工程实践

- **先做离线回放。** 官方录制视频客户端输出预测与录制动作的 L1/MSE，不等于长程任务闭环成功率。
- **区分发布包与论文设置。** 仓库提供预训练、后训练、回放和真机入口；论文主实验后训练 32k 步，发布脚本示例 40k 步。发布权重配套 SONIC 1.0。BF16 全模型不适合直接装入 32 GB 5090；官方单卡部署入口是动作模式的量化配置。
- **可复现验证。** 已通过三种服务预设的 CPU 参数预览；未加载检查点、执行模型推理、运行仿真或启动真机。

## 局限与风险

真机证据来自论文指定的 G1 外设和有限家庭场景、条件及试验次数。L2 仍由已学技能组成，不等于任意新任务或新本体零样本可用。官方提供需接受条款的权重与数据入口，5k/10k 用到的 EgoWE 不公开，公开原始数据不能独立重建完整 10k 实验。

## 结论

WE-Dream 的证据支持：在这一套 G1 长程任务上，潜动作预训练的收益可以与动作模式的部署优势同时保留。

- 比较监督信号看约 2k 小时组，比数据扩展看 2k、5k、10k 组；两者回答的问题不同。
- 按 ID、L1、L2 分开报告成功率和任务进度，尤其不要把新技能组合说成未见技能。
- 对低延迟部署，应记录服务端时间、端到端请求耗时、换窗尾部延迟与掉块率，并与动作流频率分别报告。
- 先核对手、颈、SONIC token 接口与对应控制器版本，再考虑在其他 G1 配置验证。

## 参考来源

- [论文全文与附录归档](../../sources/papers/we_dream_arxiv_2612_10741.md)
- [官方源码和发布入口归档](../../sources/repos/we-dream.md)

## 关联页面

- [世界–动作模型](../concepts/world-action-models.md)
- [动作分块](../methods/action-chunking.md)
- [移动操作](../tasks/loco-manipulation.md)
- [NVIDIA SONIC 全身控制](nvidia-sonic.md)
- [DreamZero：联合未来视频与动作的对照](paper-notebook-dreamzero-world-action-models-are-zero-shot-poli.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [作者项目页及真机演示](https://yuewangwe.github.io/WE-Dream/)
- [官方部署指南（固定源码版本）](https://github.com/YueWangWE/WE-Dream/blob/2cc2a2acbed3bc3c99048d331b4d32e2dbe2ab79/docs/DEPLOYMENT.md)
