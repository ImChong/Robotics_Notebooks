---
type: entity
tags:
- paper
- awesome-world-action-models-rcl
- rcl-wam-catalog
- repo
- china-embodied-opensource
- open-source
- project
- vla
- world-model
- alibaba
status: complete
updated: 2027-01-02
arxiv: '2511.17502'
venue: arXiv preprint
code: https://github.com/alibaba-damo-academy/RynnVLA-002
summary: 'RynnVLA-002（arXiv:2511.17502v3，达摩院/湖畔实验室/浙大）在同一 Chameleon 自回归骨干中统一动作预测与动作条件未来图像预测，通过离散动作注意力掩码避免自回归误差累积，并外接并行连续 Action Transformer 动作头以兼顾真机平滑度与推理速度；无需机器人预训练在 LIBERO 达 97.4%，SO100 真机中世界模型联合训练使总体成功率提升 50%。'
related:
- ./alibaba.md
- ./paper-shenlan-wm-07-worldvla.md
- ./paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../concepts/world-action-models.md
- ../methods/generative-world-models.md
- ../methods/vla.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
- ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
- ./humanoid-motion-intelligence.md
- ../queries/china-domestic-opensource-424-coverage.md
sources:
- ../../sources/papers/rcl_awesome_wam_2511_17502_rynnvla-002-a-unified-vision-language-ac.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
- ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
- ../../sources/repos/rynnvla-002.md
original: ../../sources/papers/rcl_awesome_wam_2511_17502_rynnvla-002-a-unified-vision-language-ac.md
institutions:
- alibaba
project_id: rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and
authors:
  - "Jun Cen"
  - "Siteng Huang"
  - "Yuqian Yuan"
  - "Kehan Li"
  - "Hangjie Yuan"
  - "Chaohui Yu"
  - "Bohan Hou"
  - "Yuming Jiang"
  - "Jiayan Guo"
  - "Xin Li"
  - "Hao Luo"
  - "Fan Wang"
  - "Deli Zhao"
  - "Hao Chen"
---

# RynnVLA-002: A Unified Vision-Language-Action and World Model

**RynnVLA-002** 是阿里巴巴达摩院（DAMO Academy）、湖畔实验室（Hupan Lab）与浙江大学联合发布的统一自回归视觉—语言—动作（VLA）与动作世界模型（arXiv:2511.17502v3，代码仓与 Hugging Face 检查点以 Apache-2.0 口径声明开源，作为前代 [WorldVLA](./paper-shenlan-wm-07-worldvla.md) 的架构与工程升级版）。

> 署名核对（2027-01-02）：[arXiv:2511.17502v3 作者元数据](https://arxiv.org/abs/2511.17502v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

在同一 Chameleon 多模态自回归骨干（65,536 共享词表）中混合训练动作预测与动作条件未来帧生成，并针对连续控制平滑度与时延瓶颈外接并行 **Action Transformer** 连续动作头与离散动作块注意力掩码，实现策略与世界模型的单模型双向互增强。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 结合语言指令与视觉观测生成动作的策略模型 |
| WM | World Model | 基于历史观测与候选动作预测未来观测的模型 |
| AWM | Action World Model | 论文用于指代同一骨干统一动作预测与动作条件图像生成的命名 |
| VQ-GAN | Vector Quantized Generative Adversarial Network | Chameleon 用于将图像离散化为 8,192 词表 token 的编码/解码器 |
| BPE | Byte-Pair Encoding | 文本子词分词器（与图像、状态、动作共享 65,536 词表） |

## 为什么重要

1. **实证 VLA 与世界模型的双向互惠：** 传统方案常把世界模型当作独立模拟器、奖励模型或先验预训练阶段；RynnVLA-002 在同一 `M_ψ` 参数空间混训两类对话数据，实验证明去掉世界模型会导致策略失去目标聚焦（表 5/6/8），而加入 VLA 数据也降低了世界模型的 FVD 与 LPIPS。
2. **揭示离散动作块在真机上的结构性局限：** 从 WorldVLA 到 RynnVLA-002 的演化给出明确消融证据——离散 token 在仿真中虽可收敛（LIBERO 93.3%），但真机样本有限时易过拟合且逐步生成抖动明显，并行连续 Action Transformer 是真机泛化与高频控制的关键修正。
3. **零机器人预训练对照锚点：** 不依赖外部海量 OXE 跨本体机器人预训练数据，在 LIBERO 连续动作下取得 97.4% 平均成功率，为中小算力团队提供高数据效率的参考基线。

## 核心原理与机制

### 1. 统一多模态词表与混合训练目标

- **共享词表编解码：** 基于 **Chameleon**（7B），将总计 65,536 个 token 划分为文本 BPE token、图像 VQ-GAN token（8,192 个离散码）以及 256 个均匀离散区间对应的状态/动作 bin token。
- **双任务混训（式 1–2）：**
  - VLA 任务：`a_t ~ π(a_t | l, s_{t-1}, o_{t-h:t})`，输入历史多视角图像（第三人称+腕部相机）与本体状态，预测未来动作块。
  - WM 任务：`ô_t ~ f(o_t | o_{t-h:t-1}, a_{t-h:t-1})`，输入历史图像与实际执行动作，预测下一帧图像。
  - 联合损失：`L = L_dis_action + L_img + α · L_conti_action`（论文实验设定 `α = 10`）。

### 2. 离散动作块注意力掩码与连续 Action Transformer

- **动作注意力掩码（Action Attention Mask）：** 针对纯自回归生成多步离散动作时的误差级联传播问题，RynnVLA-002 在计算当前动作时选择性屏蔽块内先前生成动作的注意力关联，阻断前步离散误差放大。
- **连续 Action Transformer 动作头：** 为解决 7B 自回归大模型在真实机械臂小样本下的过拟合以及串行解码带来的高延迟和轨迹抖动问题，系统外接轻量级 **Action Transformer**（参考 ACT 架构）：读取语言、图像与状态完整上下文隐状态，使用可学习动作查询并通过双向注意力并行回归整块连续动作，采用 `L1` 回归损失训练（推理阶段直接出动作块，不需要先自回归滚出未来图像）。

## 项目流程图

```mermaid
flowchart LR
  Input["输入: 语言指令 l / 历史双视角图像 / 状态 s_{t-1}"] --> Tok["多模态分词 (65536 词表: BPE + VQ-GAN + 256-bin)"]
  Tok --> Backbone["共享 Chameleon 7B 自回归骨干 (M_ψ)"]
  HistAct["历史状态与动作输入"] --> Backbone
  Backbone -->|"VLA 分支 (Action Attention Mask)"| DisAct["离散动作块 L_dis_action"]
  Backbone -->|"并行隐状态 + 可学习 Query"| ContHead["连续 Action Transformer (双向注意力 L_conti_action)"]
  Backbone -->|"WM 分支 (未来图像 token)"| FutureImg["动作条件下一帧预测 L_img"]
```

## 源码运行时序图

以下时序依据官方仓库 [`alibaba-damo-academy/RynnVLA-002 @ e548ccc`](https://github.com/alibaba-damo-academy/RynnVLA-002) 的训练与评估入口脚本梳理，主要核对路径：`rynnvla-002/exps_pretokenize/libero_goal_his_2_third_view_wrist_w_state_5_256_abiw.sh` → `pretrain_solver_awm_w_ck_action_head.py`（训练）；`rynnvla-002/eval_solver_libero_continous_w_state.py` 与 `rynnvla-002/eval_solver_lerobot_action_head_state.py`（推理评测）：

```mermaid
sequenceDiagram
  participant Caller as "eval_solver_libero_continous_w_state.py"
  participant Solver as "Solver (PretrainSolverBase)"
  participant Proc as "ItemProcessor (pre_tokenize_action_state)"
  participant Model as "ChameleonXLLMXForConditionalGeneration_ck_action_head"
  participant Helper as "Chameleon_utils / env"

  Caller->>Solver: _model_func(resume_path, action_dim=7, time_horizon=5/10)
  Solver->>Model: from_pretrained(..., bfloat16)
  Caller->>Solver: val_libero() 初始化 benchmark task_suite & 初始状态
  loop 每个测试回合与时间步
    Solver->>Solver: norm_state_min_max(state) 归一化关节与夹爪状态
    Solver->>Proc: 编码文本指令 + 双视角图像 + 状态 token
    Solver->>Helper: get_action_Chameleon_dis_awm_ck_continous_action(...)
    Helper->>Model: 前向抽取上下文隐状态并经连续 Action Transformer 解码 chunk
    Model-->>Solver: [-1, 1] 归一化连续动作块
    Solver->>Solver: unnorm_action_min_max(action)
    Solver->>Helper: env.step() 执行前 5/10/25 步动作并获取新观测
  end
```

## 评测与实验证据

### 1. LIBERO 仿真基准（arXiv:2511.17502v3 Table 1，无机器人预训练）

每任务 50 次不同初始状态 rollout，chunk size 分别为 LIBERO-Long / Spatial `K=10`、Object / Goal `K=5`：

| 模型变体 | 动作类型 | 机器人预训练 | Spatial | Object | Goal | Long | 平均成功率 |
|---|---|---|---|---|---|---|---|
| RynnVLA-002-Discrete | 离散 | 无 | 94.2% | 96.8% | 94.6% | 87.6% | 93.3% |
| **RynnVLA-002-Continuous** | 连续 | 无 | **99.0%** | **99.8%** | **96.4%** | **94.4%** | **97.4%** |

对照同表外部基线（均含大规模机器人预训练）：`π0.5` 平均 96.9%、OpenVLA-OFT 平均 97.1%、X-VLA 平均 98.1%、EO-1 平均 98.2%。

### 2. LeRobot SO100 真机评测（Table 2 & Table 5，每设置 10 次试验）

两项任务分别采集 248 与 249 条人类遥操作演示（`action_steps` 按真实频率 30 Hz 运行）：

- **Place the block inside the circle（248 demos）：** Single-Target 90.0% / Multi-Target 90.0% / w/ Distractors 80.0%（同数据微调的 `π0.5` 为 90.0% / 60.0% / 80.0%）。
- **Place strawberries into the cup（249 demos）：** Single-Target 80.0% / Multi-Target 80.0% / w/ Distractors 50.0%（`π0.5` 为 70.0% / 70.0% / 50.0%）。
- **互增强与世界模型预训练消融（Table 5 / 6 / 8）：** 引入联合 WM 目标在真机上使总体成功率相对无 WM 基线提升 50%；用 WM 预训练冷启动 VLA 在 LIBERO Goal/Object/Spatial/Long 上分别从 67.3/82.9/77.8/23.0 提升至 73.1/84.0/79.8/30.2；连续头 + 单步推理在 LIBERO Goal / Long 上的控制频率较离散无并行头显著加快。

## 与其他工作的对比

- **对比含大规模机器人预训练的外部 VLA 基线**：RynnVLA-002-Continuous 在**无机器人预训练**条件下于 LIBERO 四套件取得 **97.4%** 平均成功率（高于离散版 93.3%），与含大规模机器人预训练的 `π0.5`（96.9%）、OpenVLA-OFT（97.1%）及 X-VLA（98.1%）/ EO-1（98.2%）处于同一水平。
- **对比 `π0.5` 真机微调与无世界模型基线**：在 LeRobot SO100 两项真机任务中，多目标设置分别达到 **90.0%**（`π0.5` 60.0%）与 **80.0%**（`π0.5` 70.0%）；引入联合世界模型目标使真机总体成功率相对无 WM 基线提升 **50%**，连续头+单步推理控制频率也显著高于离散无并行头。

## 工程实践与开源状态

- **仓库与权重完整度：** GitHub 仓 `alibaba-damo-academy/RynnVLA-002`（`@ e548ccc`）完整公开 `Pretokenize` 与 `NoPretokenize` 训练脚本、`rynnvla-002/libero_util`、`data_lerobot` HDF5/分词管线及 LIBERO/LeRobot 评测脚本；Hugging Face `Alibaba-DAMO-Academy/RynnVLA-002` 已托管 LIBERO 256×256 VLA 权重与 512×512 WM / AWM 权重，另需下载 `WorldVLA` 下的 Chameleon 基础权重与 `Lumina-mGPT` 分词器。
- **许可证核查风险：** README 文本声明 Apache-2.0 并提供了 `./LICENSE` 相对链接，但截至 2026-12-11 实查 GitHub 仓库根目录（含 `.gitignore`、`README.md`、`requirements.txt`、`rynnvla-002`、`setup.py`、`xllmx`）实际缺少 `LICENSE` 文件，HF 模型卡亦未标注标准许可证标签，工程复用前需向作者确认正式合规条款。

## 局限与风险

1. **图像 token 带来的训练算力开销：** §4.3 明确说明由于自回归图像生成引入大量离散视觉 token，即使单条真机任务微调也需要约 **4 天**训练时间。
2. **真机任务复杂性与本体覆盖有限：** 实机验证目前集中于桌面 SO100 机械臂的单目标/多目标/干扰抓放，尚未扩展至移动底盘长程操作、多本体迁移或柔性可变形物体交互。
3. **推理阶段未走闭环想象校验：** 策略部署时直接由并行连续头输出动作块，不在线滚出未来世界视频做候选动作重排或碰撞前瞻过滤。

## 结论

RynnVLA-002 用扎实的对比消融证明“同一多模态主干内联合学习动作与动作条件世界预测”可产生稳定的双向增益，同时清晰界定了“离散动作 token（需注意力掩码抑错）→ 并行连续 Action Transformer（真机提速与抗过拟合）”的工程过渡必要性。

- **何时选用离散掩码分支 vs 连续动作头：** 仿真多任务或全离散词表统一研究可检验离散分支（93.3%），真机小样本部署应直接启用连续 Action Transformer 头（`--head ct` 口径）。
- **数据管线取舍：** 对海量离线数据多次实验应走 `Pretokenize`（提前生成 tokens JSON），快速改 prompt/分辨率则走 `NoPretokenize`。
- **合规自检：** 仓库根目录当前缺实体 `LICENSE` 文件且 HF 无 license tag，商用前须确认授权。
- **训练成本预期：** 基于 Chameleon 的联合图像 token 训练周期较长，需预留多卡算力或先用连续动作头做下游精调。

## 关联页面

- [阿里巴巴（Alibaba）](./alibaba.md) — 所属公司研发总览与模型路线图
- [WorldVLA（前代方法）](./paper-shenlan-wm-07-worldvla.md) — 前代纯离散自回归动作世界模型基座
- [Awesome World-Action Models（RCL）](./paper-rcl-wam-robot-learning-control-survey.md) — WAM 综述列表条目
- [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) — WAM 象限横向定位
- [World Action Models（WAM）](../concepts/world-action-models.md) — 概念边界与联合/级联分类
- [Generative World Models](../methods/generative-world-models.md) — 生成式世界模型方法脉络
- [VLA](../methods/vla.md) — 视觉–语言–动作模型主线
- [Manipulation](../tasks/manipulation.md) 与 [Locomotion](../tasks/locomotion.md)
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) · [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md) · [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) · [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)

## 参考来源

- [RynnVLA-002 论文归档](../../sources/papers/rcl_awesome_wam_2511_17502_rynnvla-002-a-unified-vision-language-ac.md) — `arXiv:2511.17502v3` 全文与版本核对
- [RynnVLA-002 源码归档](../../sources/repos/rynnvla-002.md) — `alibaba-damo-academy/RynnVLA-002 @ e548ccc` 与 HF 权重核查
- [RCL Awesome WAM 总表](../../sources/papers/rcl_awesome_wam_catalog.md) · [Awesome World-Action Models 归档](../../sources/repos/awesome-world-action-models-rcl.md)
- [国内具身开源全景（2026-09-06）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 官方入口：[arXiv:2511.17502](https://arxiv.org/abs/2511.17502) · [GitHub 仓库](https://github.com/alibaba-damo-academy/RynnVLA-002) · [Hugging Face 模型库](https://huggingface.co/Alibaba-DAMO-Academy/RynnVLA-002)

## 推荐继续阅读

- [arXiv:2511.17502v3 原文 PDF](https://arxiv.org/pdf/2511.17502) — 查看 Table 3–8 完整注意力掩码与世界模型预训练消融
- [RynnVLA-Latent](./paper-rynnvla-latent.md) 与 [RynnUnify](./paper-rynnunify.md) — 达摩院后续从离散图文表征走向 3D 潜动作与 MoT 统一大脑的演进线
