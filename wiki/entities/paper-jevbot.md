---
type: entity
project_id: jevbot
arxiv: "2612.38446"
project: https://aigeeksgroup.github.io/JevBot/
code: https://github.com/AIGeeksGroup/JevBot
weights: https://huggingface.co/AIGeeksGroup/JevBot
status: complete
updated: 2026-12-25
tags: [paper, robotics, robot-use-agent, imitation-learning, reinforcement-learning, pku]
summary: "将机器人的下一末端关键帧写成八组离散选择，一次前向而非逐 token 生成，经仿真示范与组相对强化学习训练。"
original:
  - ../../sources/papers/jevbot-arxiv-2612-38446.md
sources:
  - ../../sources/papers/jevbot-arxiv-2612-38446.md
  - ../../sources/repos/jevbot.md
  - ../../sources/sites/jevbot-project.md
  - ../../sources/models/jevbot.md
related:
  - ../methods/robot-policy-learning.md
  - ../methods/imitation-learning.md
  - ../concepts/robot-use-agent.md
  - ./rlbench.md
  - ./paper-pear-robot-use-rl.md
---

# JevBot：一次前向决策的机器人使用智能体 / Embodied Decision Models as Efficient Robot-Use Agents

## 一句话定义

让多模态决策模型直接输出下一末端关键帧的离散类别，交由运动规划器执行，不逐 token 生成推理文本。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 机器人使用智能体 |
| BC | Behavior Cloning | 仿真关键帧行为克隆 |
| RURL | Robot-Use Reinforcement Learning | 仿真在线机器人使用强化学习 |
| GRPO | Group Relative Policy Optimization | 同一初始状态分组比较 |
| DAPO | Decoupled Clip and Dynamic Sampling Policy Optimization | 截断比率及动态过滤组 |
| LoRA | Low-Rank Adaptation | 分阶段低秩微调 |

## 为什么重要

将离散动作决策从长文本生成中剥离，能降低模型计算成本；但规划器负责轨迹生成与实际执行，不能把一次模型前向理解为整个硬件控制环。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 北京大学（Peking University）、Maincode Research |
| 作者 | Tianshan Zhang、Arsh Chawla、Akira Zhao、Yue Yang、Hao Tang、Zeyu Zhang |
| 论文 | arXiv:2612.38446v1，2026-12-23，24 页 |
| 基座 | Matilda Decision v1，Qwen3.8-27B |
| 公开范围 | RLBench 仿真采集、训练、评估与 LoRA 权重；未见 RM75 专用真机部署或孪生适配工程，GitHub 主分支未见许可证文件 |

## 核心原理

### 输入 / 输出契约

训练、标准评估输入为四张 256×256 RGB（front、left shoulder、right shoulder、wrist）及 JSON：语言指令、末端实测位置（cm）、欧拉角（rad）、夹爪宽度（cm）、关键帧序号、最近三次关键帧的 pos_bins / rot_bins / open；约 601 输入 token。仿真成功信号、距离、物体位姿不作为模型输入。最后位置 hidden state 经 FP32 线性头输出 1036 logits（不是 1036 维关节指令）；8 段各自选类。

| 零基半开区间 | 类别 | 解码范围 |
|---|---|---|
| [0,200) | x | [-0.3,0.7] m |
| [200,400) | y | [-0.5,0.5] m |
| [400,600) | z | [0.6,1.6] m |
| [600,744) | roll | [-180,180)° |
| [744,888) | pitch | 同上 |
| [888,1032) | yaw | 同上 |
| [1032,1034) | gripper | 0 关闭、1 打开 |
| [1034,1036) | collision flag | 0 避碰、1 允许规划忽略碰撞 |

位置每档 5 mm、姿态每档 2.5°，取档中心，欧拉角 xyz 转为 xyzw 四元数，输出绝对末端位姿而非速度或增量。碰撞旗标属于论文动作接口，不构成安全保证；真机必须有独立安全约束。源码裸模块的 bins 默认 100×72，作业脚本 jobs/common.sh 才默认 200×144，评估程序检查 train_state.json 的 bins 是否匹配。

### 训练步骤

1. 仿真示范中提取夹爪变化或停顿位置的 PerAct 关键帧；离散化后通过规划器回放，只保存成功回放，约 97.3k 训练关键帧。
2. 18 任务各 1000 示范，先 500 条/任务训练 2 epoch，再 1000 条/任务 1+2 epoch。冻结视觉，rank32/alpha64 LoRA 微调语言投影与关键帧头；四张 B200 共 8.5 小时。
3. 同一任务、变体及初始状态 8 个 rollout 分组，二值成功奖励归一化；过滤全成/全败组；每段 top-5、T=1 采样，按组优势更新，DAPO clipping [0.8,1.28]，2 epoch×4 minibatch，无 KL。任务抽样按 max(0.03,p(1-p))，40 更新共 9600 rollout，四张 B200 9.2 小时。评估默认贪心。
4. 每轮预测下一绝对关键帧，由规划器移动再操作夹爪，重新观测；规划无解时当前轮仍消耗，任务终止或满 25 关键帧停止。

## 流程总览

```mermaid
flowchart LR
    A["仿真示范"] --> B["关键帧提取和离散回放"]
    B --> C["BC：LoRA 和关键帧头"]
    C --> D["RURL：同初态分组二值奖励"]
    D --> E["冻结部署策略"]
    F["RGB、语言、末端实测状态"] --> E
    E --> G["1036 logits，八个类别"]
    G --> H["解码绝对末端目标及夹爪"]
    H --> I["运动规划与执行"]
    I --> F
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant J as jobs/kf_eval.sbatch
    participant A as kf_eval.py
    participant S as sim_worker.Worker
    participant G as gpu_pool.GpuPool
    participant M as Matilda backbone + kf_head
    J->>A: 200x144 bins，四相机
    A->>G: 载入逐阶段 LoRA 和最终头
    A->>S: reset_kf(task, variation, seed)
    loop 成功、终止或25关键帧
        S-->>A: instruction, robot, images, env
        A->>G: kf.request 构造可见输入后 kf_pred
        G->>M: prepare 后一次前向与八段 argmax
        M-->>A: 八类别
        A->>S: kf.decode 后 step_kf
        S-->>A: 新观测、成功/无效状态
    end
    A->>A: eval_episodes.jsonl 与 eval_summary.json
```

这是公开 RLBench 主评估链，不是作者 RM75 真机部署代码；robot_use/loop.py 的单选增量接口属于另一实验分支，不能当成最终关键帧策略。

## 与机器人使用智能体及专用策略的评测对比

| 实验 | 结果及条件 |
|---|---|
| RLBench-18 | 4 次各 25 初态×18任务，共1800次；1064 成功，均值59.1%±1.6%，BC 53.6%、单次40更新58.7% |
| RUA 比较 | PEAR 19.56%、Fast-RUA 18.22%；协议与学习数据不同 |
| 3D/VLA 比较 | PerAct 49.4%、SAM2Act 86.8%、BridgeVLA 88.2%、ActiveVLA 91.8%，后几项采用3D输入；不是全方法领先 |
| 延迟 | A800，3 warmup 后10次模型前向中位0.331s，BF16骨干/FP32头，排除仿真和规划；PEAR low 54.5s、xhigh 217s，Fast-RUA 8.21s |
| 真机 | 已标定 RM75 MuJoCo 孪生适配6240条仿真示范后，真机4项抓取持稳任务100/120（cube 24、carrot 26、banana 22、chili 28，各30）；数字孪生166/200 |
| 真机计时 | 19 个五轮试验共95个模型请求，中位0.214s（两视角），每试验中位52.4s含通信/规划/运动 |

四个无训练决策模型在作者单选步进协议下合计1800回合零成功；BC+DAgger步进接口12.9%。0.5 cm/2.5°关键帧重放上限89.8%；独立 xyz 可能组合出不同目标的坐标，联合粗细头反而从53.6%降至48.2%。Insert Peg、Place Cups、Stack Blocks、Stack Cups 仅0–2%；受限于 RGB、粒度及目标选择。

## 结论

JevBot 的价值在于用决策分类与外部规划缩短 RUA 的单轮计算，而非证明大模型可直接接管关节控制。

- 区分1036分类logits、8个类别、连续末端位姿与底层关节轨迹。
- 将一次前向耗时与含运动的端到端周期分别测量。
- 真机零真实示范不是零目标本体适配；RM75 孪生定制了6240条模拟演示。
- 关键帧分类对接触精度、长程计划与多目标存在明显限制。
- 单臂抓取持稳结果不能推广到双臂或全身控制。

## 工程实践

公开 README 的训练/评估流程需要 CoppeliaSim 4.1.0、PyRep、RLBench、Matilda 基座；NVIDIA CUDA12.8 或 AMD ROCm7.1 路径。HF 适配器按三次 BC 后两次 RL 顺序合并；DAgger 为单选动作消融，不合并进最终策略。27B BF16 权重本身约54 GB量级，不适合8GB显存直接加载。当前未执行 GPU、仿真或真机。

## 局限与风险

示范依赖仿真专家；精度、目标绑定和较长计划能力有限。公开仓库未见真实 RM75 适配脚本、实机评估原始轨迹及安全验证；代码可访问不等于已确认许可允许商用。论文、源码、权重均按各自版本与适用许可分别判断。

## 关联页面

- [Robot-Use Agent](../concepts/robot-use-agent.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [模仿学习](../methods/imitation-learning.md)
- [RLBench](./rlbench.md)
- [PEAR Robot-Use RL](./paper-pear-robot-use-rl.md)
- [Agentic Robotics 纵深](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文全文归档](../../sources/papers/jevbot-arxiv-2612-38446.md)
- [官方源码核查](../../sources/repos/jevbot.md)
- [项目页归档](../../sources/sites/jevbot-project.md)
- [权重归档](../../sources/models/jevbot.md)

## 推荐继续阅读

- [论文全文与附录](https://arxiv.org/html/2612.38446v1)
- [公开评估入口](https://github.com/AIGeeksGroup/JevBot/blob/ace808349ffd2b2c6130138981bb24584e250746/rlbench_rl/kf_eval.py)
