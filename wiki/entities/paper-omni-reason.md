---
type: entity
project_id: omni-reason
tags: [paper, video-generation, computer-vision, evaluation, flow-matching]
status: complete
updated: 2026-12-10
venue: "Author preprint"
project: "https://omni-reason.com/"
code: "https://github.com/hokindeng/omni-reason"
summary: "Omni-Reason 将视频、文字指令与可选参考素材统一成视频到视频接口；在作者的 170 类主评测中通过 101 类，不是未见任务通过 101 类。"
original: ../../sources/papers/omni_reason_author_preprint_2026.md
sources:
  - ../../sources/papers/omni_reason_author_preprint_2026.md
  - ../../sources/sites/omni-reason.md
  - ../../sources/repos/omni-reason.md
related:
  - ../methods/video-generation-workflow.md
  - ../methods/generative-world-models.md
  - ../concepts/flow-matching-embodied-policy.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# Omni-Reason: A General Video Model That Solves More Than 100 Computer Vision Tasks / 用统一视频模型完成百余种计算机视觉任务

## 一句话定义

Omni-Reason-1 是一个以视频作答的视觉模型：输入源视频和一句任务指令，必要时加独立参考图像或视频；输出可以是带标记的画面、修复后的视频或预测结果，而不是文本答案。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
| --- | --- | --- |
| TV2V | Text + Video to Video | 用文字说明如何从输入视频生成答案 |
| RV2V | Reference + Video to Video | 另给参考素材作为外观、身份或其他约束 |
| VAE | Variational Autoencoder | 编解码视频像素与潜变量 |
| VLM | Vision-Language Model | 评测中按任务要求判断输出视频是否完成目标 |

## 为什么重要

同一个输出接口可以承载不同类型的结果，但视频看起来合理并不代表完成任务。论文将可用的功能结果与画质或像素相似度分开检查：目标是否正确、运动是否保留、时序和空间关系是否一致，都需要按具体任务检验。

## 核心机制

从 LTX-2.3 的视频组件初始化，生成 Transformer 约 13B 参数，不包含文本编码器等配套组件。视频与参考素材编码为干净条件，目标则以带噪视频潜变量参与训练。角色、同角色槽位、对齐状态与视觉模态嵌入区分源、参考与目标。注意力允许目标读取条件，但不让条件读取带噪目标；共用条件流匹配目标，只对目标 token 计算损失。

```mermaid
flowchart TD
    I["源视频与任务指令"] --> C["编码干净条件和角色"]
    R["可选参考视频或图像"] --> C
    C --> A["定向注意力：目标读条件"]
    N["带噪目标视频潜变量"] --> A
    A --> F["流匹配：训练只监督目标"]
    F --> V["推理生成答案视频"]
    V --> E["按任务条件和视频证据判定完成"]
```

完整数据集包含 340 类任务、约 3,066 万样本对。模型先训练首批 100 类，再扩至 170 类、约 231 万条训练记录，最后仍在这 170 类混合数据上继续优化；其余 170 类没有用于这些任务训练阶段。论文使用 AWS Trainium 与 Neuron 后端训练，不是由 Amazon 单独发布的模型。

## 工程实践

以固定提交中的 CUDA 实现为例，入口 `model/run.py` 进入 `omni_reason.cli`，读取配置与输入、解析权重和处理器。管线准备阶段通过 VAE 编码媒体和参考窗口，编码指令并打包角色与位置。采样器按条件生成目标潜变量，再经 VAE 解码；命令行保存 MP4 及推理配置。Trainium2 是独立的 Neuron 环境，不等同于在 CUDA 环境切换一个设备参数。

```mermaid
sequenceDiagram
    participant U as 调用方
    participant C as 推理 CLI
    participant P as OmniReasonPipeline
    participant M as 视频模型与 VAE
    U->>C: 选择源视频、指令和可选参考
    C->>P: 解析权重与媒体窗口
    P->>M: 编码媒体并打包指令与条件
    loop 采样步
        P->>M: 按输入约束更新目标潜变量
    end
    M-->>C: 返回解码视频
    C-->>U: 保存 MP4 和推理配置
```

官方 CUDA 短片示例建议至少 48 GB 显存和 64 GiB 主机内存。论文附录 E.3 的 5.8× 是 **一整台 16 芯片 Trainium2 实例对单张 RTX PRO 6000** 的 97 帧热态采样比较，不是单芯片加速比或端到端服务延迟。仓库提供推理、训练、评测和数据构造入口；模型所用 LTX 派生组件及数据各有条款，不应把项目自有贡献的 Apache-2.0 当作整套权重或数据的许可证。数据和评测包按官方平台访问流程获取。本次仅作论文核对与源码静态阅读，未运行模型。

### 源码运行时序图

官方仓库 `hokindeng/omni-reason` 提供模型推理/评测/部署入口 `pipelines/tasks/tv2v/Task_278/scripts/run_training_feature_census.py`、`pipelines/tasks/tv2v/Task_278/scripts/freeze_training_screening_policy.py` 与 `training/omni_reason_training/launcher.py`（代码检出 `nonnegative_int, main`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as pipelines/tasks/tv2v/Task_278/scripts/run_traini
    participant SRV as pipelines/tasks/tv2v/Task_278/scripts/freeze_tra
    participant MOD as training/omni_reason_training/launcher.py
    participant ROB as omni_reason_training
    CLI->>SRV: Start policy runner via nonnegative_int
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model main
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 实验与评测

| 设定 | 论文中 Omni-Reason-1 的结果 | 比较口径 |
| --- | --- | --- |
| Full（Main） | 101/170 类任务通过（59.4%）；最强对照 MiniMax H3 为 19/170 | 同类任务的新样本，GPT-6 Astra 按任务核心规则看视频证据；每类至少 5 中 3 通过 |
| Transfer | 16/170 类（9.4%）；未微调 LTX-2.3 Base 为 2/170 | 任务类别不在本文的专项训练阶段中；无进一步训练，不意味着底座预训练从未见过类似数据 |
| Mini | 59.6% | 论文比较 13 个系统，取都有输出的 141 个固定样本；公开 Mini 包共 170 个，非同一分母 |

主评测的视频修复类别通过率为 96.8%，视觉推理类别仅 29.4%；任务间差距很大。原文另报告视角转换错误和外部基准上运动保留不足。少量样本、模型裁判误差、基线接口对时长和参考素材的限制都会影响结论。

## 与其他模型对比

同一底座 LTX-2.3 Base 在 Full 通过 1/170 类，在 Transfer 通过 2/170 类。与仅比较不同厂商模型相比，这个同底座对照更能说明专项训练有效，但没有隔离数据覆盖、训练时长与新增条件编码各自的贡献。

## 结论

适合研究如何把视觉操作转成可检查的视频结果。未来画面或动作可视化只表示视频预测，不输出机器人控制指令，也不证明物理可行性或真机完成率。

- 想复测同类任务，固定 Full 的样本、指令、阈值，并另外记录每种任务的失败现象。
- 想判断迁移，单独报告 Transfer；不能把已训练类别上的 101 类与未训练类别混用。
- 想选推理硬件，记录机器、帧数、采样步数和冷／热态；不要把热态采样当应用总耗时。

## 局限与风险

显式通过只衡量生成视频在当前评测规则下是否达到目标。不要用作者裁判的结果代替独立测评，也不要用短片结果推定长序列或机器人执行效果。

## 关联页面

- [视频生成与编辑流程](../methods/video-generation-workflow.md)：输入条件和输出检查要一起固定。
- [生成式世界模型](../methods/generative-world-models.md)：区分生成可视化未来与能用于规划的环境动力学。
- [具身策略的流匹配](../concepts/flow-matching-embodied-policy.md)：相同的生成思想可以用于不同输出，此处学习目标是视频潜变量而非机器人动作。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照跨基准评测分母差异、裁判模型误差与闭环任务验收边界。

## 参考来源

- [作者预印本归档](../../sources/papers/omni_reason_author_preprint_2026.md) · [项目页归档](../../sources/sites/omni-reason.md) · [源码归档](../../sources/repos/omni-reason.md)
- [作者预印本](https://hokindeng.com/preprint.pdf) · [官方项目](https://omni-reason.com/) · [代码仓库](https://github.com/hokindeng/omni-reason)

## 继续阅读

- [评测协议与样本入口](https://platform.omni-reason.com/bench)
- [模型卡与部署指南](https://huggingface.co/Omni-Reason/Omni-Reason-1)
