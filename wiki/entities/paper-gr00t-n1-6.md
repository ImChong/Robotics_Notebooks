---
type: entity
project_id: gr00t-n1-6
tags: [vla, humanoid, nvidia, foundation-policy, lerobot, diffusion-policy]
status: complete
updated: 2026-12-25
project: https://research.nvidia.com/labs/gear/gr00t-n1_6/
code: https://github.com/NVIDIA/Isaac-GR00T
code_scope: "Isaac-GR00T n1.6.1-release 固定版本与 GR00T-N1.6-3B / N1.6-G1-PnPAppleToPlate 模型卡"
project_distinction: "N1.6 为 2025-12-15 官方技术发布，未找到独立 arXiv；不同于 N1 论文、N1.5 FLARE 版本与 N1.7 GA。"
venue: "NVIDIA GEAR 技术发布 · 2025-12"
summary: "GR00T N1.6 将原生宽高比视觉骨干、32 层流匹配动作头、相对动作块和新增双臂/全身机器人数据结合；独立版本的工程接口与真机结果以官方技术页、模型卡、固定代码为准。"
related:
  - ./gr00t-mimic-blueprint.md
  - ./paper-hrl-stack-34-gr00t-n1.md
  - ./paper-gr00t-n1-5.md
  - ./paper-gr00t-n1-7.md
  - ./isaac-gr00t.md
  - ./gr00t-wholebodycontrol.md
  - ./paper-gr00t-dreams-synthetic-trajectories.md
  - ../methods/vla.md
  - ../tasks/loco-manipulation.md
original:
  - ../../sources/sites/gr00t-n1-6-gear.md
  - ../../sources/repos/isaac-gr00t-n1-6-release.md
sources:
  - ../../sources/sites/gr00t-n1-6-gear.md
  - ../../sources/repos/isaac-gr00t-n1-6-release.md
  - ../../sources/papers/gr00t_n1_arxiv_2503_14734.md
  - ../../sources/sites/gr00t-sim-dataset-card.md
---

# NVIDIA GR00T N1.6

## 一句话定义

N1.6 是 NVIDIA 于 2025-12-15 发布的 3B 级跨本体视觉语言动作模型，使用可变分辨率 VLM 和 32 层流匹配 DiT 生成连续动作块。它是版本技术发布，不是另一个有独立 arXiv 号的论文；官方 README 仍引用 N1 白皮书。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉、语言、本体状态到动作 |
| VLM | Vision-Language Model | 视觉语言骨干 |
| DiT | Diffusion Transformer | 流匹配动作块去噪网络 |
| RTC | Real-Time Chunking | 连续重规划时的动作块衔接 |
| WBC | Whole-Body Control | 全身控制 |
| DAgger | Dataset Aggregation | 汇入执行偏差状态的专家纠正 |

## 为什么重要

相比 N1.5，N1.6 不是仅增加深度：视觉骨干在预训练期间打开顶四层、去掉后置四层适配器；动作头从 16 增至 32 层；多数本体改用状态相对动作；加入数千小时 YAM、AgiBot Genie-1、仿真 Galaxea R1 Pro（BEHAVIOR）和 Unitree G1 全身操作数据。它提供从通用双臂策略走向行走操作的可检查接口，但不等价于低层全身控制器。

## 核心原理

官方发布称骨干为内部 Cosmos-Reason-2B 变体；实际公开检查点配置 `model_name=nvidia/Eagle-Block2A-2B-v2`。这不是 N1.7 的 Cosmos-Reason2-2B 公开骨干。模型卡还提到 flow matching 与 world-modeling 联合目标，但未公开完全对应训练细节；不能据此假设推理时存在未来视频解码。模型卡通用示意文字写了 T5，而固定配置明确为 Eagle，应以具体检查点代码为准。

```mermaid
flowchart LR
  V["RGB 多视角与语言"] --> B["Eagle VLM 特征"]
  S["本体状态及 embodiment"] --> P["分本体状态编码"]
  N["高斯噪声动作块"] --> D["32 层 DiT"]
  B --> D
  P --> D
  D --> U["4 步流匹配积分"]
  U --> A["裁剪、分组、反归一化及相对转绝对"]
  S --> A
  A --> E["机器人接口与低层控制"]
  E --> V
  E --> S
```

预训练报告为 300k 更新、全局 batch 16384，后训练 10k–30k 步、全局 batch 不超过 1024；README 给出适配新本体的数千步示例，不应混作原始训练配方。

## 工程实践

公开 HF base 检查点约 3.287B 参数，BF16 权重约 6.57 GB；实际运行还需要 VLM 缓存、激活及框架显存，8 GB 显卡不保证能直接部署。用官方固定版本而非当前 main。原始配置最大状态与动作维均 128，模型内部动作块 50 步，去噪 4 步；`decode_action` 裁切有效 horizon 与动作组，再转换为本体控制语义。

| 公开处理器配置 | 视觉 | 有效动作步数 | 关键动作组 |
|---|---|---:|---|
| Base / GR1 | 单头部 RGB | 16 | 左右臂、左右手（相对），腰（绝对） |
| Base / BEHAVIOR R1 Pro | 头、双腕 | 32 | base、torso、双臂、双夹爪（混合） |
| Base / RoboCasa Panda Omron | 双侧、腕 | 16 | 末端位置、旋转、夹爪、base、模式 |
| G1 PnPAppleToPlate 微调 checkpoint | 单 ego RGB | 30 | 双臂相对，双手、腰、base height、navigate 绝对表示 |

G1 的状态包含双腿、腰、双臂、双手；底盘高度、导航命令表示及低层动作接口见 [GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md)。G1 tag 在专用检查点里出现，base 处理器没有该配置。动作块长度不是自由度，也不是电机控制频率。

README 的单视角、4 步、torch.compile 端到端延迟报告为 RTX 5090 37 ms（27.3 Hz）、H100 38 ms、RTX 4090 44 ms、Thor 105 ms；这是策略前向吞吐，不是 27.3 Hz 电机驱动内环。部署先确认实际前向时间、动作执行时基、通信 jitter、传感器状态延迟与 WBC 的动作解释。以 LeRobot v2 + `meta/modality.json` 构造数据；先开环 MSE，随后闭环评测。相对动作通常更平滑，但数据不足时会积累偏差；发布建议检查预训练/后训练统计，必要时补收 DAgger 纠正样本，RTC 在真机验证而非默认假定。

## 源码运行时序图

固定 `n1.6.1-release` 的 `Gr00tPolicy`、`Gr00tN1d6Processor` 与 model action head：

```mermaid
sequenceDiagram
  participant C as Robot client
  participant S as PolicyServer
  participant P as Gr00tPolicy
  participant R as Gr00tN1d6Processor
  participant M as Gr00tN1d6
  C->>S: video, state, language
  S->>P: get_action
  P->>R: modality preprocessing
  R-->>P: padded inputs and embodiment
  P->>M: get_action
  M->>M: backbone and four Euler steps
  M-->>P: normalized action_pred
  P->>R: decode_action with state
  R-->>P: per-group action
  P-->>S: action and info
  S-->>C: action chunk
  C->>C: execute via robot control
```

运行入口：`uv run python gr00t/eval/run_gr00t_server.py --embodiment-tag GR1 --model-path nvidia/GR00T-N1.6-3B`；微调 `gr00t/experiment/launch_finetune.py`。本次核对固定源码与公开配置，未运行 GPU 训练或真机。

## 官方项目页的 N1.5 与 N1.6 评测对比

| 本体/任务 | N1.5 | N1.6 |
|---|---:|---:|
| YAM 方块抓放 | 33.8% | 98.8% |
| YAM 棒状物抓放 | 21.3% | 92.3% |
| YAM 双手递送 | 59.5% | 88.0% |
| YAM 水果抓放 | 100% | 95% |
| YAM 叠毛巾 | 67% | 93% |
| YAM 叠 T 恤 | 16.5% | 80% |
| AgiBot Genie-1 叠 T 恤、清理餐桌、水果包装（依次） | 69/66/73% | 73/68/73% |
| YAM 接管 | 18.3% | 59.8% |
| YAM 轨道插入 GPU | 81% | 88% |
| G1 行走抓瓶 | 86.6% | 98.3% |
| G1 水果放盘 | 93.8% | 96.4% |
| G1 架子抓放 | 67% | 79.2% |
| G1 多站移动操作 | 60% | 67% |

各值来自项目页图表脚本，非独立复验。没有找到每个任务试次数与随机种子；不得由图表直接推导通用真机成功率，也不能用 N1.7 评测数字替代。

## 结论

N1.6 把跨本体动作表示、数据扩充与更大的网络结合；官方 15 个任务对照多数提升，仍存在下降或持平项目。对工程复用更重要的是读懂实际 checkpoint 的 action schema，并把 VLA 动作块与 WBC 执行频率分开。

## 局限与风险

- 未发现独立 N1.6 完整学术论文；官方技术发布与模型卡不是完整训练数据清单，也没有公开全部内部生成/筛选配方。
- N1.6.1 的仓库根 LICENSE §3.3 限非商业科研，README 仍有 Apache-2.0 声明；独立权重 LICENSE 限非商业研究/评估。具体组件许可应逐项检查，不能援引 N1 或 N1.7 的许可覆盖本版本。
- README 自述后训练在相同 seed 等设置下仍有约 5–6% 运行间差异；上述结果未独立复现。专用 G1 checkpoint 不代表 base 对任意本体零样本可用。

## 关联页面

- [N1 原始白皮书](./paper-hrl-stack-34-gr00t-n1.md)、[N1.5](./paper-gr00t-n1-5.md)、[N1.7](./paper-gr00t-n1-7.md)
- [Isaac-GR00T 工程平台](./isaac-gr00t.md)、[GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md)
- [GR00T-Mimic 模拟轨迹与视觉增强](./gr00t-mimic-blueprint.md)
- [GR00T-Dreams 合成数据蓝图](./paper-gr00t-dreams-synthetic-trajectories.md)
- [VLA](../methods/vla.md)、[移动操作](../tasks/loco-manipulation.md)

## 参考来源

- [GEAR 发布及 HF 模型卡核查](../../sources/sites/gr00t-n1-6-gear.md)
- [固定源码、模型配置及接口](../../sources/repos/isaac-gr00t-n1-6-release.md)
- [公开模拟数据卡](../../sources/sites/gr00t-sim-dataset-card.md)

## 推荐继续阅读

- [GEAR 官方发布](https://research.nvidia.com/labs/gear/gr00t-n1_6/)
- [N1.6-3B 模型卡](https://huggingface.co/nvidia/GR00T-N1.6-3B)
- [G1 专用 checkpoint](https://huggingface.co/nvidia/GR00T-N1.6-G1-PnPAppleToPlate)
