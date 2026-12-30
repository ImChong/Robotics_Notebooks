---
type: entity
project_id: look-ahead-together
arxiv: "2612.45387"
project: https://look-ahead-together.github.io/
code: https://github.com/y-y-sheng/Look-Ahead-Together-Act-Locally
weights: https://huggingface.co/YuYangSheng/Look-Ahead-Together-Act-Locally
tags: [paper, multi-robot, manipulation, imitation-learning, diffusion-policy, nvidia, ntu]
status: complete
updated: 2026-12-30
summary: "共享Brain利用机器人多视图对齐未来3D特征，每台机器人用独立策略和残差指导模块生成自己的动作，保持控制接口与局部可替换性。"
original:
  - ../../sources/papers/look-ahead-together-2612-45387.md
sources:
  - ../../sources/papers/look-ahead-together-2612-45387.md
  - ../../sources/sites/look-ahead-together-project.md
  - ../../sources/repos/look-ahead-together.md
related:
  - ../tasks/bimanual-manipulation.md
  - ../methods/diffusion-policy.md
  - ./robotwin.md
---
# Look Ahead Together, Act Locally：共享预测大脑与局部多机器人控制

[论文](https://arxiv.org/abs/2612.45387v1) · [项目](https://look-ahead-together.github.io/) · [代码](https://github.com/y-y-sheng/Look-Ahead-Together-Act-Locally) · [模型](https://huggingface.co/YuYangSheng/Look-Ahead-Together-Act-Locally) · [演示数据](https://huggingface.co/datasets/YuYangSheng/Look-Ahead-Together-Act-Locally)

## 一句话定义

共享 Brain 根据所有机械臂视角预测共同未来，向各自独立的动作模型提供专属 guidance，协调时空依赖而不合并成单个联合动作头。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | Brain 视觉语言模型 |
| VGGT | Visual Geometry Grounded Transformer | 训练期未来3D特征教师 |
| DP | Diffusion Policy | 局部扩散动作策略 |
| EMA | Exponential Moving Average | 评估采用权重平均 |
| FiLM | Feature-wise Linear Modulation | U-Net局部条件 |

## 为什么重要

各臂会抓不等于协作：例如一只臂未放好底层积木而队友已经尝试叠放，局部动作都合理但联合任务失败。全局共享预测可以填补队友进度不可见的问题，又不必把所有动作绑定到同一策略。

## 核心原理

- Brain Qwen2.5-0.5B、冻结DINOv2和SigLIP；各臂4个query，跨臂query双向注意，选第8/13/18/23层，按token拼为16×896/臂。对齐 t+8 帧（20Hz，0.4s）的冻结VGGT多视角特征261×2048/臂；未来图像和教师仅用于训练，不是可交互物理世界模型。
- 单臂扩散策略预训200轮，冻结Brain并缓存，先adapter50轮，再联合本地策略150轮。12处零初始化残差 cross-attention；局部当前与最近一帧视觉（2×128）、本体（2×9）、语言128，共402维条件。100步去噪，16步chunk执行前8步（公开代码取 action_pred[2:10]）；8维输出关节目标。
- 模块替换仍需新Expert适配训练，其他模型及Brain可保持冻结；不是随意接入陌生本体的免训练策略。

## 流程总览

```mermaid
flowchart TD
    A["所有机器人当前RGB和指令"] --> B["共享 Brain"]
    F["训练期未来多视角 VGGT"] -. 对齐监督 .-> B
    B --> G1["机器人1 专属指导"]
    B --> G2["机器人2 专属指导"]
    O1["机器人1 局部状态"] --> E1["独立 Action Expert 1"]
    O2["机器人2 局部状态"] --> E2["独立 Action Expert 2"]
    G1 --> E1
    G2 --> E2
    E1 --> R["联合执行和重新观测"]
    E2 --> R
    R --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant S as scripts/eval.py run_episode
    participant B as BrainPredictor
    participant A as ArmRunner
    participant P as ActionExpert
    participant R as RoboFactory env
    R-->>S: 当前多臂相机和关节状态
    S->>B: predict(images)
    B-->>S: 多层多臂 latent
    loop 各臂预测
        S->>A: 本地历史和对应臂 latent
        A->>P: set_guidance 后 predict_action
        P-->>A: 本地 chunk
        A-->>S: 截取的动作序列
    end
    loop 执行初始片段
        S->>R: env.step 联合动作字典
    end
    R-->>S: 新状态
```

## 评测与对比

| 条件 | 成功率 | 说明 |
|---|---:|---|
| RoboFactory 六任务 | 86.8 ± 3.0% | 2–4机器，3训练seed×300回合/任务 |
| 同预训练局部 DP | 62.0% | Brain增益对照 |
| 同预训练联合 DP | 42.9% | 同资源对照 |
| RoboTwin 2.0 四双臂任务 | 73.5% | 100回合/任务，clean，对比55%/53% |
| H=0/current alignment | 68% | 未来监督消融 |
| 仅冻结VLM / 无对齐联合训练 | 72.8% / 9.8% | 区分预训练与未来引导 |
| 单视图 / 单深度 | 80.8% / 81.2% | 多视角及多层贡献 |

GR00T N1.7替代两相机臂后拍照72→78%（同种子100回合），另两任务75.7→84.7%、83.3→89.0%，是适配训练并固定其余控制器。不是三seed总体性能。

## 工程实践：通信与时延

四机器人320×240 RGB8，上行900KiB/次；下降4臂×16×896×FP32=224KiB/次。20Hz、每8步更新要求400ms预算；单H200实测中位599.15ms（Brain72.37ms，动作526.52ms），至少超199.15ms，尚未算网络。在当前公开仿真循环是所有臂一起生成完再逐步执行；论文称可复用旧指导，但没有网络层、过期门禁或真机断链实验。工程验收必须检查时间戳、同步窗口、gaps、p99，并限制旧guidance年龄及碰撞风险。

## 结论

主要价值是全局预测引导和控制模块化的组合，不是仅把图像集中起来。

- 复现需用同示范和seed对比预训练局部/集中式基线。
- 不将未来特征对齐解释为可调动作的物理仿真器。
- 每臂单独升级时重新适配并测联合任务；不要仅验收单臂动作。
- 20Hz是控制频率；测得重规划不满足400ms计算预算，不能声称已实时。
- 发布权重 Brain+16各臂（单训练seed）约12.45GB，官方代码只覆盖RoboFactory，不等于全部论文实验复现。

## 局限与风险

全仿真实验；遮挡、跨视角几何误差会沿指导传递。数据300条重新采集，原PlaceFood/三臂叠块数据存在物体/相机偏差，不能忽略；完整预处理缓存约1.5TB。MIT代码与action experts、Brain mixed/guidance教师权重非商用条款须分别确认。公开代码 B→C optimizer restart 和三臂叠块末段batch1024配置区别于论文一般表述。

## 关联页面

- [双臂协同操作](../tasks/bimanual-manipulation.md)
- [Diffusion Policy](../methods/diffusion-policy.md)
- [RoboTwin](./robotwin.md)
- [多机器人协作纵深](../../roadmap/depth-multi-robot-collaboration.md)

## 推荐继续阅读

- [固定版本训练细节](https://github.com/y-y-sheng/Look-Ahead-Together-Act-Locally/blob/90b970b9037e4c4fdb42e9f08fbf6ca740c05dec/docs/details.md)

## 参考来源

- [论文全文归档](../../sources/papers/look-ahead-together-2612-45387.md)
- [项目与模型数据核对](../../sources/sites/look-ahead-together-project.md)
- [源码归档](../../sources/repos/look-ahead-together.md)
