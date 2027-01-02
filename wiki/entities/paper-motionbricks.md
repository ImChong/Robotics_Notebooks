---
type: entity
tags: [paper, motion-generation, humanoid, generative-model, nvidia, siggraph-2026, unitree-g1, groot, motion-prior]
status: complete
updated: 2027-01-02
arxiv: "2604.24833"
venue: "SIGGRAPH 2026"
related:
  - ../methods/motionbricks.md
  - ./motion-bricks-cpp.md
  - ./kimodo.md
  - ./gr00t-wholebodycontrol.md
  - ./nvidia-sonic.md
  - ./unitree-g1.md
  - ./ardy.md
  - ../overview/humanoid-amp-motion-prior-survey.md
original:
  - ../../sources/papers/motionbricks.md
sources:
  - ../../sources/papers/motionbricks.md
  - ../../sources/sites/motionbricks-project.md
  - ../../sources/repos/gr00t_wholebodycontrol.md
  - ../../sources/repos/motion-bricks-cpp.md
summary: "MotionBricks（NVIDIA SIGGRAPH 2026 / ACM TOG，arXiv:2604.24833）：模块化潜空间生成骨干 + Smart Primitives，单模型覆盖 350k+ 技能、报告 ~15k FPS/~2 ms；GR00T WBC 运动意图层，G1 已演示；独立官方仓已发布 SOMA/G1 推理运行时，完整训练资产须另核查。"
authors:
  - "Tingwu Wang"
  - "Olivier Dionne"
  - "Michael De Ruyter"
  - "David Minor"
  - "Davis Rempe"
  - "Kaifeng Zhao"
  - "Mathis Petrovich"
  - "Ye Yuan"
  - "Chenran Li"
  - "Zhengyi Luo"
  - "Brian Robison"
  - "Xavier Blackwell"
  - "Bernardo Antoniazzi"
  - "Xue Bin Peng"
  - "Yuke Zhu"
  - "Simon Yuen"
---

# MotionBricks：模块化潜空间实时运动生成

**MotionBricks**（*Scalable Real-Time Motions with Modular Latent Generative Model and Smart Primitives*，[arXiv:2604.24833](https://arxiv.org/abs/2604.24833)，[项目页](https://nvlabs.github.io/motionbricks/)，**ACM TOG · SIGGRAPH 2026**，NVIDIA Research）提出 **大规模实时生成式运动框架**：单一神经网络骨干在 **350,000+** 运动片段上建模，报告 **~15,000 FPS / ~2 ms** 延迟，并通过 **Smart Primitives** 为零样本组合导航与物体交互提供统一接口；已嵌入 **GR00T Whole-Body Control** 作为运动意图层。

> 署名核对（2027-01-02）：[arXiv:2604.24833v1 作者元数据](https://arxiv.org/abs/2604.24833v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**用模块化潜空间骨干 + Smart Primitives 把「速度/风格/关键帧式意图」实时变成可执行全身轨迹，取代脆弱动画图与单体式大 Transformer。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VQ | Vector Quantization | 运动离散 token；与 FSQ 等用于多头 tokenizer |
| WBC | Whole-Body Control | GR00T 全身控制栈；MotionBricks 为其供给参考轨迹 |
| G1 | Unitree G1 Humanoid | 论文与预览 Demo 的机器人验证平台 |
| UE5 | Unreal Engine 5 | 项目页 2:40 无剪辑游戏级演示环境 |
| AMP | Adversarial Motion Prior | 判别式运动先验；MotionBricks 代表生成式演进 |
| FPS | Frames Per Second | 论文报告单卡 ~15k 生成吞吐 |
| TOG | ACM Transactions on Graphics | SIGGRAPH 2026 发表期刊 |

## 核心信息

| 字段 | 内容 |
|------|------|
| **机构** | NVIDIA Research（ETH Zürich、SFU、UT Austin 等合作） |
| **arXiv** | [2604.24833](https://arxiv.org/abs/2604.24833) |
| **会议** | SIGGRAPH 2026 / ACM TOG |
| **规模** | 350k+ clips；单骨干 |
| **性能** | ~15,000 FPS；~2 ms latency（论文/项目页） |
| **开源（截至 2026-09-15）** | **部分开源** — [GR00T-WholeBodyControl/motionbricks](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/main/motionbricks) 预览（G1 交互 Demo + 合成训练管线）；完整 GR00T 嵌入版 **待发布** |

## 为什么重要

- **实时 + 大规模技能库**：把生成式运动从「离线文本扩散」推到 **控制环可用的毫秒级 API**，与 [Kimodo](./kimodo.md) 的 **高质量约束扩散** 形成同生态 **延迟档位** 对照。
- **Smart Primitives 零样本组合**：locomotion 与 object interaction 用统一代理关键帧/命令接口，无需 per-task 微调或动画图布线（项目页 2:40 UE5 Demo **无 foot-locking/blending**）。
- **机器人落点明确**：G1 演示 + GR00T WBC 一体化；社区 [motion-bricks.cpp](./motion-bricks-cpp.md) 已提供 **C++/GGML** 部署路径。

## 流程总览

```mermaid
flowchart TB
  D[多源运动数据 350k+ clips] --> T[多头 Tokenizer<br/>Root / Pose / Contact]
  T --> B[模块化潜空间生成骨干]
  SP[Smart Primitives<br/>locomotion / object] --> B
  B --> R[Root Module → Pose Module]
  R --> Dec[Refinement Decoder]
  Dec --> OUT[全身轨迹]
  OUT --> WBC[GR00T WBC / G1 跟踪]
```

## 源码运行时序图

预览代码 **已开源**（Python，GR00T 单仓子目录）：

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户 / Demo
  participant SP as Smart Primitive 接口
  participant MB as motionbricks 预览栈
  participant G1 as G1 仿真/真机

  U->>SP: 速度/朝向/风格或关键帧
  SP->>MB: 条件化潜空间生成
  MB->>MB: Root 规划 → Pose token → 解码
  MB-->>G1: 参考全身轨迹
  G1->>G1: WBC / SONIC 跟踪执行
```

工程入口见 [GR00T-WholeBodyControl/motionbricks](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/main/motionbricks)；无 Python 场景见 [motion-bricks.cpp](./motion-bricks-cpp.md)。

## 评测结果

| 维度 | 要点 |
|------|------|
| In-betweening | 项目页展示优于 6 个 SOTA 基线（侧面对比） |
| 规模 | 单模型 350k+ skills |
| 延迟/吞吐 | ~2 ms / ~15k FPS |
| 机器人 | Unitree G1 全身控制演示 |

## 与其他工作对比

> 下表只做 **定位对照**：本页数字来自论文与项目页，与下列各页不共享同一评测协议，吞吐/延迟数字尤其依赖硬件与实现，不可直接横比。

| 对照 | 差异读法 |
|------|----------|
| [Kimodo](./kimodo.md) | 同生态的两个 **延迟档位**：Kimodo 走 **文本 + 运动学约束的扩散编辑**，强在质量与可控编辑；MotionBricks 走 **命令式实时生成**（~2 ms），强在控制环内可用。选型问的是「离线出一段好动作」还是「每个控制周期都要一段」 |
| [ARDY](./ardy.md) | 同为交互式生成路线，但骨干形态不同：ARDY 是 **自回归扩散**；MotionBricks 是 **模块化潜空间 + 多头 tokenizer**（Root / Pose / Contact 分头），后者把实时性放在首位 |
| [AMP 运动先验](../methods/amp-reward.md) | 代表 **判别式** 运动先验一支：用判别器给 RL 打「像不像数据」的奖励，技能库随判别器与数据集绑定；MotionBricks 是 **生成式** 演进——直接产出参考轨迹，单骨干覆盖 350k+ clips，不必 per-skill 重训判别器 |
| 传统动画图 / blend tree | 论文要替代的默认做法：状态机 + 混合树需人工布线，技能越多越脆；项目页 UE5 Demo 强调 **无 foot-locking / blending** 即为此条的直接证据 |
| [SONIC](./nvidia-sonic.md) | **不是竞品而是下游**：MotionBricks 出的是参考全身轨迹，物理执行仍交给跟踪/WBC 层。读本页时不要把生成吞吐当成真机跟踪成功率 |
| [motion-bricks.cpp](./motion-bricks-cpp.md) | 同一方法的 **社区 C++/GGML 移植**，非独立方法；能力边界以 NVIDIA 预览 + parity 报告为准，Smart Object 全谱与 Kimodo style 转换仍不完整 |

## 结论

**MotionBricks 把「生成式运动」做成可嵌入控制栈的实时意图 API，而不是离线动画工具。**

- **真影响指标**：单骨干能否在 **350k+** 技能上保持 **毫秒级** 推理，并用 Smart Primitives **零样本** 组合导航与交互。
- **机器人读法**：把它放在 **VLA/任务层之下、WBC/跟踪层之上**；轨迹仍须 [SONIC](./nvidia-sonic.md) 等执行，不要跳过物理层。
- **与 Kimodo**：Kimodo 强 **文本与运动学约束编辑**；MotionBricks 强 **实时命令式 locomotion + 游戏/机器人 API**。
- **开源策略**：当前优先查阅 **NVlabs/motionbricks 独立官方仓**；完整训练资产与 GR00T WBC 对接以两个官方仓最新文档为准。
- **部署备选**：[motion-bricks.cpp](./motion-bricks-cpp.md) 提供 G1 GGUF + 可选 GGML SONIC，但 Smart Object 全谱与 Kimodo style 转换仍不完整。

## 局限与风险

- **官方已开放独立推理运行时（训练资产另核查）**：预览版不含项目页承诺的「完全嵌入 GR00T robotics formulation」训练栈。
- **UE5 Demo ≠ 机器人开箱**：游戏级展示依赖引擎侧资源与神经生成组合；机器人复现以 G1 预览与 parity 报告为准。
- **社区 C++ 移植非官方**：数值与能力边界以 NVIDIA 预览 + LocalAI parity 为准。

## 关联页面

- [MotionBricks（方法页）](../methods/motionbricks.md) — 技术细节主入口
- [motion-bricks.cpp](./motion-bricks-cpp.md) — C++/GGML 部署
- [Kimodo](./kimodo.md) — 同生态文生运动与约束扩散
- [GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md) — 官方预览母仓
- [ARDY](./ardy.md) — 交互式自回归扩散对照

## 工程实践：独立官方仓已发布

2026-11-17 核实 [NVlabs/motionbricks](https://github.com/NVlabs/motionbricks) 为官方独立代码仓，公开 SOMA/G1 的 ONNX 运行时、Hugging Face safetensors checkpoint、Smart Primitive 编辑器与 Demo。原来的 GR00T-WBC 目录为早期 G1 预览，**不能再把完整推理运行时写成待发布**；但训练数据、训练算法源码和推理权重的开放边界仍要分别核查。

README 安装入口：`git lfs pull`、`uv sync`。可运行 `uv run python docs/examples/generate_once.py`，或 `uv run python docs/examples/locomotion_loop.py --model unitree_g1`。首次构建 TensorRT plan 需 NVIDIA GPU；生成的是运动学轨迹，不等于保证可安全真机执行。

## 新版官方运行时序图

核对 [runtime_api.md](https://github.com/NVlabs/motionbricks/blob/main/docs/runtime_api.md) 的 `MotionBricksUnitreeG1Engine`、`generate_animation`、`MotionRecorder`。四帧上下文与 1–4 帧目标反复链式生成，`output.num_frames` 定义有效帧数，输出由 recorder 回馈下一轮输入。

```mermaid
sequenceDiagram
 autonumber
 actor U as 应用
 participant E as MotionBricksUnitreeG1Engine
 participant I as context / target
 participant O as DOFAnimationBuffer
 participant R as MotionRecorder
 U->>E: 加载 G1 ONNX 与 TensorRT plan
 U->>E: create_input() / create_output()
 U->>I: 更新四帧上下文与目标姿态
 I->>E: update_from_poses()
 E->>O: generate_animation(context, target, output)
 O->>R: sample(time) / 记录已播放姿态
 R-->>I: 回填下一段上下文
```

## 参考来源

- [sources/papers/motionbricks.md](../../sources/papers/motionbricks.md)
- [sources/sites/motionbricks-project.md](../../sources/sites/motionbricks-project.md)
- [sources/repos/gr00t_wholebodycontrol.md](../../sources/repos/gr00t_wholebodycontrol.md)

## 推荐继续阅读

- [NVIDIA MotionBricks 项目页](https://nvlabs.github.io/motionbricks/)
- [GR00T-WholeBodyControl 文档](https://nvlabs.github.io/GR00T-WholeBodyControl/)
