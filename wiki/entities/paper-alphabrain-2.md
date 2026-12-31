---
type: entity
tags: [paper, vla, test-time-training, long-horizon, manipulation, cross-embodiment, alphasquare, cuhk, hitsz, pku, xjtu, hkust, hkust-gz]
status: complete
updated: 2026-12-31
project_id: alphabrain-2
venue: "AI² Robotics XLab 技术报告（2026-12-29；arXiv:2612.45040 已被移除）"
project: https://alphabrain2.ai2robotics.com/
code: https://github.com/AlphaBrainGroup/AlphaBrain2_0_RoboCasa365
arxiv: "2612.45040"
summary: "智平方 XLab 4.8B VLA：AlphaData 统一80D，多模态任务编排、SynapMem 快权重恒定开销、流匹配不确定性监测；RoboTwin 93.22%、RoboCasa365 64.67%、AlphaBot 2 77.5%；已公开 RoboCasa365 eval-only 推理仓，HF 权重匿名 401，无训练代码。"
original:
  - ../../sources/papers/alphabrain-2-technical-report-202612.md
  - ../../sources/sites/alphabrain-2.md
sources:
  - ../../sources/papers/alphabrain-2-technical-report-202612.md
  - ../../sources/sites/alphabrain-2.md
  - ../../sources/repos/alphabrain2_0_robocasa365.md
  - ../../sources/blogs/wechat_robotics_forward_alphabrain2_2026-12-31.md
related:
  - ../methods/vla.md
  - ../methods/robot-agent-harness.md
  - ./paper-robottt-test-time-training-vla-context.md
  - ./paper-neurovla.md
---

# AlphaBrain 2.0：类脑具身基础模型、超长记忆与动作置信度监测

[官方项目页](https://alphabrain2.ai2robotics.com/) · [技术报告 PDF（72 页）](https://ai2r-files.oss-rg-china-mainland.aliyuncs.com/research/AlphaBrain-2.0-Technical-Report.pdf) · [RoboCasa365 评测推理仓](https://github.com/AlphaBrainGroup/AlphaBrain2_0_RoboCasa365)

| 机构 | 智平方（AI² Robotics）XLab、香港中文大学、哈尔滨工业大学（深圳）、北京大学、西安交通大学、香港科技大学（广州）、香港科技大学 |
|---|---|
| 发布 | 2026-12-29 技术报告，榜单比较截止 12 月 23 日；[`arXiv:2612.45040`](https://arxiv.org/abs/2612.45040)（2026-12-28 提交）已被管理员移除（PDF HTTP 404） |
| 项目负责人 | Weiyu Guo，完整名单见报告第72页 |
| 开放状态 | **部分开源（2026-12-31 复核）：** 已公开 [`AlphaBrainGroup/AlphaBrain2_0_RoboCasa365`](https://github.com/AlphaBrainGroup/AlphaBrain2_0_RoboCasa365)（commit `ed90710053`，2026-12-24，MIT 附上游归因条款，**eval-only**）；无训练代码与 RoboTwin/RoboDojo 发布；脚本指向的 HF 权重 `AlphaBrain2/AlphaBrain2_0_RoboCasa365` 与 `AlphaBrain2/RoboTwin` 匿名访问均返回 **HTTP 401** |

## 一句话定义

把多来源物理对齐的示范、外部智能体可选空间提示、固定大小的历史快权重和去噪路径不确定性结合成一个 4.8B 通用操作策略；在固定低层动作周期内执行分段连续控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉、语言到连续机器人动作 |
| TTT | Test-Time Training | 用每次观察更新小型快权重状态 |
| TBPTT | Truncated Backpropagation Through Time | 训练记忆时分段反向传播 |
| FLU | Forward-Left-Up | 各数据来源统一右手坐标约定 |
| DiT | Diffusion Transformer | 流匹配动作专家的 Transformer 结构 |
| CUSUM | Cumulative Sum | 累积持续偏高的不确定性，触发告警 |
| SNN | Spiking Neural Network | 可替代 DiT 的探索性脉冲动作头 |

## 为什么重要

长时程操作不止需要语义推理：当前画面未必看得到已放过的杯子，直接叠加全部历史会逐步耗尽推理预算，而错误标定、时间戳或输入相机角色在预训练时也可能导致错误的运动监督。AlphaBrain 2.0 将这些问题分为数据、任务接口、记忆和监测四层，并分别给出实验依据。

## 流程总览

```mermaid
flowchart TB
  raw["真机遥操作 / UMI / Ego2Robot / 仿真"] --> align["AlphaData 对齐、质检、AlphaLabel 标注与固定预算采样"]
  align --> train1["Stage 1：FM + FAST + 子任务文本"]
  train1 --> train2["Stage 2：冻结基座，训练 SynapMem 慢权重"]
  cams["当前三视图、任务、可选空间条件"] --> vlm["Qwen3-VL-4B-Instruct"]
  state["当前80D状态 + 有效位掩码"] --> act["DiT 动作支路"]
  vlm --> act
  memory["上一调用快权重 W(t-1)"] --> act
  train2 -.-> act
  act --> chunk["50 x 80 动作块；执行前16步"]
  act --> unsure["已算去噪速度总变差 + CUSUM"]
  vlm --> update["干净记忆支路：状态 + 16寄存器"]
  state --> update
  memory --> update
  update --> next["更新后的 W(t)，供下一调用"]
  unsure --> review["异常时请求纠正、降速或暂停"]
  review -.-> cams
```

上图对应报告 §2–5、图23–25 的 **DiT 主路径**；SNN 变体与独立脊髓反射是另一条可选设计，不把二者测时混为主模型全链路。

## 核心机制

### 1. AlphaData：先筛掉错误物理监督，再平衡分布

统一各来源的状态/动作单位、参考坐标、关节/图像时间关联；轨迹检查（关节限位、速度、jerk、悬停等）、视频检查（曝光、模糊、重复帧等）及多模态检查（匿名相机角色、FK 投影与轮廓 IoU、腕相机冻结）。报告图10 中，配对非平滑轨迹的 FM 损失在 chunk offset 1 为干净数据的12.85倍；主视图遮黑使动作专家干净梯度一致性 +0.823 下降至 −0.230。不是闭环成功率。

AlphaLabel 用本体信号提议边界、轻量分割器筛选，冻结 VLM 为已有分段命名，再由动作分类器纠正。编码 32 个原子动作、23 类场景；ABC-130k 97 条未见任务上 Joint F1 43.2（最佳商业基线21.1），并非控制成功率。Ego2Robot 双分支使用人体3D手部关键点及相机标定，GPU IK 候选筛选 + CPU 认证，另一支路抹手/背景修补/深度合成；双臂 IK 平均通过77.37%，刚体杯子交接96.25%、折沙发毯40.95%，说明平行夹爪重定向不是任意灵巧操作。

七维数据统计包括任务、场景、物体、原子动作组成、动作转移、路径几何与速度；固定预算下来源内温和重加权，避免让稀有噪声样本或同一人体视频派生的多个 embodiment 主导。初始/语义/动作成分权重 0.75/0.05/0.20，采样要求每轨迹先遍历各可用时刻再重复，最多两次。

### 2. 80D 接口与实际控制频率

报告表5（Python 半开区间）。状态和动作具有同维容器，但含义不同；机器人形态不支持的维度均按 mask 排除而非猜测关节值。

| 左臂 | 右臂 | 状态 | 动作 |
|---|---|---|---|
| [0,7) | [29,36) | 绝对关节角 | 下一步绝对关节目标 |
| [7,10) | [36,39) | 末端位置 | 相对观测时刻的位移 |
| [10,16) | [39,45) | rot6d | 前三维轴角增量、后三维零掩码 |
| [16,17) | [45,46) | 夹爪开度 | 绝对开度目标 |
| [17,29) | [46,58) | 至多12指关节 | 绝对指关节目标 |
| [58,61)（共享） | — | 平面位姿 | 平面速度 |
| [61,62)（共享） | — | 躯干升降位移 | 升降速度 |
| [62,80)（共享） | — | 保留、零掩码 | 保留、零掩码 |

输入最多三幅256×256画面、任务文字、可选子任务/每臂3D目标位姿/每臂2D目标点/主摄像头子目标图与80D本体状态。Qwen3-VL-4B-Instruct 36层主干（4.44B）、16层动作专家（268M）、SynapMem 76M，总约4.8B。

常规主路径每次预测 **50×80**，10 Euler 步积分，执行前16个动作。按 30Hz 动作速率约0.533秒/次调用，名义约1.875次/秒模型重规划，不是30Hz全量模型推理。RoboTwin 另用20 Euler步。几何条件只有标定有效才写入，2D 点使用归一化0–1000坐标；空间条件可省略、不新增网络参数。外部子任务与内部生成子任务共享 assistant turn；训练进行独立条件 dropout，30% 子任务隐藏于动作专家上下文。

### 3. SynapMem：先读再写，而非把全部历史拼到提示中

每 DiT block 16个64维 head 各有64→256→64快权重网络；基座先在无记忆情况下联合训练流匹配、FAST 与子任务预测。Stage 2 冻结基座，仅训练记忆模块慢权重与寄存器，顺序处理轨迹、TBPTT 将快权重跨连续子序列带入但截断梯度。推理时动作支路只读 W(t-1)，17 个 token 的干净支路另做一次更新；避免未执行尾动作与去噪随机性污染记忆。

总快权重8.5M数值（FP32 约34MB，76M 是整个记忆层参数数目）。对历史长度 T 的单步复杂度与持久状态为 O(1)，但这是压缩而非无损记录。16,384次调用在名义30Hz、16步/次下覆盖约2.43小时；图30为单卡系统计算成本测试，不等于同一真机完成连续2.43小时任务。无记忆开销相比，约1.96×每次调用延迟、峰值显存1.00×；历史再长此开销不增加。训练特征缓存和批步较逐步实现提速2.8×，不是推理提速。

### 4. 去噪路径与 SNN 边界

取执行前16步和有效维度上的预测速度，计算各 Euler 步相邻速度差范数之和，除以速度范数平均值（带 epsilon 下界），得到无量纲曲率/总变差代理。每次继续累积相对正常成功轨迹校准基线的超额值，突破 CUSUM 阈值时，可暂停/降速/请求人工或外部 reviewer。它不增加模型前向，但只监测条件给定后动作生成的不确定性；自信的错误视觉理解可能漏检，合理多模态动作可能误报，不是形式化安全证书。

§4.4.2 SNN 是低功耗的探索性动作专家设计，GSR 按逻辑门抑制二值脉冲，使用 LIF、Q-Former、GRU、FiLM 和基于监督动作损失的 R-STDP 混合微调。博客的20ms/0.4W 脊髓反射及九设置0.69/真机0.94探测率缺少本报告对应独立详细协议，应与 NeuroVLA 前期证据分开，不能宣称4.8B整模型只需20ms、0.4W或已完成端侧长期自主在线 RL。

## 源码运行时序图

以下时序对齐已公开的 **eval-only** 仓库 [`AlphaBrainGroup/AlphaBrain2_0_RoboCasa365`](https://github.com/AlphaBrainGroup/AlphaBrain2_0_RoboCasa365)（`ed90710053`，归档见 [sources/repos/alphabrain2_0_robocasa365.md](../../sources/repos/alphabrain2_0_robocasa365.md)），仅覆盖 **RoboCasa365 推理评测**路径，不含训练代码；该发布配置中 `memory.enabled=false`、`harness.mode=null`，未启用 SynapMem 快权重支路。

```mermaid
sequenceDiagram
  autonumber
  participant SH as scripts/serve.sh & eval_50tasks.sh
  participant SRV as code/serve_release.py
  participant WS as WebsocketPolicyServer + BatchExecutor
  participant POL as BatchPolicy (AlphaVLA)
  participant RUN as scripts.v2.eval.rollout
  participant WRK as worker.py / robocasa.Environment
  participant SIM as RoboSuite / RoboCasa v1.0.1

  SH->>SRV: 启动策略服务 (ckpt, config.inference.json)
  SRV->>POL: load_model (Qwen3-VL-4B + 16层 DiT) & warmup
  SRV->>WS: 启动 WebSocket 服务并写 ready_file
  SH->>RUN: 合并 scene manifest (seed7/seed17)
  RUN->>WRK: forkserver 拉起并行 worker
  WRK->>WS: 连接 WebSocket 获取 server metadata 契约
  WRK->>SIM: gym.make 并 reset (seed)
  loop 每个重规划周期 (replan_steps=15)
    SIM-->>WRK: 三视图 RGB + 本体状态
    WRK->>WRK: ObservationHistory (sparse12) 维护观测窗口
    WRK->>WS: WebsocketClientPolicy.infer(examples)
    WS->>POL: BatchExecutor 组批 -> _predict_action
    POL-->>WS: 50x12 native actions (10 Euler 步)
    WS-->>WRK: msgpack 返回动作块
    WRK->>SIM: advance 执行前 15 步并更新历史
  end
  WRK-->>RUN: 回合结果 (success/steps/queries)
  RUN-->>SH: summarize_results.py 汇总分拆指标
```

关键复现路径：`scripts/download_ckpt.sh`（当前 HF 匿名访问返回 **401**）→ `scripts/serve.sh` 启动 `code/serve_release.py`（包一层显存采样与 `BatchExecutor._execute` hook）→ 另一终端跑 `scripts/eval_smoke.sh` 或 `scripts/eval_50tasks.sh`。源码中 `alphavla.py`、`server_policy.py` 等标注承袭 `starVLA` `QwenPI_v3`（MIT），`memory/write_rules/gd.py` 注释指明梯度写规则公式对齐 JAX `ttt_robottt.py`。

### 发布配置与技术报告关键差异（2026-12-31 源码核查）

| 配置项 | 技术报告通用协议 | RoboCasa365 发布配置（`eval_configs/`） |
|---|---|---|
| `execution_steps` / `replan_steps` | **16**（30 Hz 约 0.533 s） | **15**（`action_horizon=50`、`denoising_steps=10`） |
| 记忆机制 | SynapMem（`memory` 模块快权重） | **`memory.enabled: false`**，改用 `observation_history.mode: "sparse12"`（含首帧与 `[-6,-4,-2,0]`，`multiscale_video` `256` / `[256,384]`） |
| Harness / ICL / Sensors | 支持四类空间提示与高频传感器 | **`harness.mode: null`**、`icl.enabled: false`、`sensors.enabled: false` |
| 相机顺序与几何 | 最多三视图 256×256 | `["left", "right", "wrist"]`，`frame_flag: true`，`camera_pe: true`（`dims: 32`） |

## 实验与基线对比（作者报告）

| benchmark | 结果及协议 |
|---|---|
| LIBERO | 98.3%，四套；并非表13最高总分 |
| LIBERO-Plus | 9,334/10,030=93.06%，高于π0.5 85.2%，低于 Motubrain 95.09% |
| RoboTwin 2.0 | 93.22% = Clean94.92%、Random91.52%，50任务两设置各100次，RGB、20 Euler 步 |
| RoboCasa365 | 64.7% non-agent，50任务×30次×5 seeds，Composite-Unseen 48.0% |
| RoboDojo | 50.87 score 与46.83% success 分开，42任务、6300次，Precision仍较弱（32.83%） |
| AlphaBot 2 实机 | 8任务各10次，62/80=77.50%；π0.5 47/80、GR00T N1.7 43/80 |
| 七阶段长任务 | 十次调饮平均6.1/7（87.14%阶段进度），最长188秒示例，不是完整成功率 |
| 记忆诊断 | 匹配训练预算，normalized success 相对无记忆基线 2.43×、无 Stage2 为1.80×、每次重置为0.41× |

报告中基准结果均来自同一预训练起点的各任务 SFT，并不是统一冻结权重零样本在所有本体上的成绩。对照榜单为2026-12-23快照且配置可能不同；真实试验规模有限，未进行独立复现。

## 结论

- 选择模型时先检查 80D 接口各槽位的物理语义与 mask，再谈跨本体迁移；把状态 rot6d 与动作3D轴角拆开，否则会给错误控制器目标。
- 记忆状态固定的是资源复杂度，而不是历史无损容量；1.96×延迟固定仍需和实际部署预算比较。
- 数据对齐与质量审计往往是模型增益的重要前提，不能从 SFT 榜单反向证明某一独立模块有效。
- CUSUM 可作为额外异常信号，不能替代独立真实传感器与硬件保护。
- 此代已公开 RoboCasa365 **eval-only** 推理代码，但 HF 权重匿名访问返回 401 且无训练代码；接入前先核实权重开放与许可证范围。

## 工程实践

基于已公开的 [`AlphaBrain2_0_RoboCasa365`](https://github.com/AlphaBrainGroup/AlphaBrain2_0_RoboCasa365) 仓库，可先复用 `eval_configs/` 契约并核对自身机器人 SDK 的 80 维映射单元测试：检查左/右臂槽位、无效槽归零、参考系与单位、关节/动作模式，以及 `execution_steps`（报告通用 16 步 vs RoboCasa365 实发 15 步）与重规划周期；若后续使用 SynapMem 变体，还需记录快权重会话版本、观测时间戳与动作生效时间，区分记忆读取、写入及终止事件。

## 局限与风险

- **开放与可复现边界（2026-12-31 复核）：** ① [`arXiv:2612.45040`](https://arxiv.org/abs/2612.45040)（2026-12-28 提交）已被 arXiv 管理员因提交者当时无权同意许可协议移除（`/pdf/2612.45040` 返回 HTTP 404）；② GitHub 仓 `AlphaBrain2_0_RoboCasa365` 仅含 RoboCasa365 eval-only 推理与评测代码（根 `LICENSE` 为 MIT 并附上游归因条款），**无训练代码与数据处理源码**；③ 脚本指向的 Hugging Face 权重 `AlphaBrain2/AlphaBrain2_0_RoboCasa365`（及检索可见的 `AlphaBrain2/RoboTwin`）匿名 HTTP 请求均返回 **401**；④ 2026-12-31 自本主机访问 `alphabrain2.ai2robotics.com` 与 OSS PDF 超时，沿用 2026-12-29 通读 SHA256 记录。
- **公开榜单与媒体报道核验边界：** 2026-12-31 检查 `robotwin-platform.github.io/leaderboard`、`robodojo-benchmark.com` 前端 bundle 与 `robocasa.ai/leaderboard.html` 均未见 AlphaBrain 条目（结果目前属作者自评）。[机器人前瞻 2026-12-31 报道](../../sources/blogs/wechat_robotics_forward_alphabrain2_2026-12-31.md) 中“同步开源模型”与实测状态不符；“RoboDojo 成功率达 GR00T N1.7 的 36 倍”未附同协议基线绝对值（反推约 1.30%，与 RoboCasa365 公开提交中 GR00T N1.7 的 29.78% 属不同基准不可混推）；“APEC 7 天 1 万杯饮品”“洁净车间/产线部署”“前三个月全量回流后转事件触发回流”“错误率较上一代下降 40%”“团队背景与履历”属媒体/公司自述，无独立审计或报告协议对应。
- **算力与缺失项：** 未实际运行推理/GPU/机器人实验。仅按 BF16 4.8B 权重计算约 9.6GB（8.94GiB），不含 activations 等，不能假设可直接在 8GB GPU 运行。报告没有 LIBERO-Pro 独立成绩，博客提及不能当作榜单数字。

## 关联页面

- [VLA](../methods/vla.md)：输入输出与连续动作专家。
- [Robot Agent Harness](../methods/robot-agent-harness.md)：空间引导与低层实际执行契约。
- [RoboTTT](./paper-robottt-test-time-training-vla-context.md)：固定快权重状态的对照，不同之处在记忆支路是否写入带噪动作。
- [NeuroVLA](./paper-neurovla.md)：同类脑启发栈的独立先前论文，代码不等于本代开放。
- [VLA 纵深路线](../../roadmap/depth-vla.md)

## 参考来源

- [官方72页报告全文归档](../../sources/papers/alphabrain-2-technical-report-202612.md)
- [官方项目博客、权重和代码状态核验](../../sources/sites/alphabrain-2.md)
- [AlphaBrain2_0_RoboCasa365 评测推理仓归档](../../sources/repos/alphabrain2_0_robocasa365.md)
- [机器人前瞻 2026-12-31 报道归档与核验](../../sources/blogs/wechat_robotics_forward_alphabrain2_2026-12-31.md)

## 推荐继续阅读

- [原厂 AlphaBrain 2.0](https://alphabrain2.ai2robotics.com/)
- [AlphaBrainGroup/AlphaBrain2_0_RoboCasa365](https://github.com/AlphaBrainGroup/AlphaBrain2_0_RoboCasa365)
- [RoboTTT 原论文](https://arxiv.org/abs/2607.15275)
