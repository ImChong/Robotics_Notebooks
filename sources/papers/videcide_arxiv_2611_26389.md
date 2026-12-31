# ViDecide: Teaching Video Diffusion Models to Reason and Plan Step by Step

- **类型：** paper
- **作者：** Kaiwen Zhang、Yiming Gao、Zeqi Xiao、Xintao Wang、Pengfei Wan、Kun Gai、Xingang Pan
- **机构：** 南洋理工大学 S-Lab、KlingAI Research（可灵 AI 研究团队）、香港中文大学
- **原文：** [arXiv:2611.26389v1](https://arxiv.org/abs/2611.26389v1) · [PDF](https://arxiv.org/pdf/2611.26389v1)
- **项目页：** [ViDecide](https://kevin-thu.github.io/ViDecide/) · [归档](../sites/videcide.md)
- **代码：** [Kevin-thu/ViDecide](https://github.com/Kevin-thu/ViDecide) · [归档](../repos/videcide.md)
- **模型 / 数据：** [模型](https://huggingface.co/Kevin-thu/ViDecide) · [数据](https://huggingface.co/datasets/Kevin-thu/ViDecide-Data)
- **核对范围：** 2026-12-31 核读 v1 PDF 全部28页（正文、引用、补充材料 A–F、公式、表1–7和S1–17、图注），PDF SHA256 `84ca1881a6a913257935b89fb3b4800ce4c352c805a7c130206a7d1c45c8ee28`；项目页全部文字和表格另核对，未另行逐帧检视所有视频或独立复现实验。
- **通读：** 已完成

## 原文要点

- §3.1–3.2：初始图像 o0 与任务文字 c 条件下，逐段分解 p(X_i|X_<i,o0,c)，每段从噪声去噪而非整段视频并行生成；训练 teacher forcing 保持历史干净，当前段独立加噪。图中一段是 K 个 **VAE latent 帧**，Wan2.2 每 latent 帧对应4个像素视频帧（初始帧单独编码），K=1/8 对应约0.25/2秒视频内容（16fps），不是 robot action chunk 或实际控制周期。末尾红框视觉 EOS 由生成目标学习，不另训终止预测器；边框≥70%红时停止，最长20秒。
- §3.3：Flow Matching 的 x_t=(1-t)x_0+tε，v=ε-x_0。训练时将 t' 经 s*t'/(1+(s-1)*t') 映射到高噪声，让模型更多推断被遮住的下个状态。s=10：训练 shift，不是推理多做10步；Wan 评估使用 sampling shift 5、每段5个 UniPC 去噪步、不用 CFG。
- §3.4：CFT 用可验证反馈收集失败生成视频，从首错之前的分支点重新采样4条续段，保留整体成功的续段，定位首次分歧 d，而非直接把首个违规帧当作致错决策。对同一历史，把失败噪声 ε^-_d 与成功替代片段 X^+_d 组成新 Flow Matching 对；校正损失以0.5概率 t=1，其余从决策聚焦分布抽样，成功后缀仍用通常目标，前缀仅作条件；混合专家视频防退化。非策略梯度，不需要用 scalar reward 反传整段视频，但仍依赖规则评估器。
- §4.1 / A–B：VideoRLVR 每游戏9,500训练/500验证/1,000测试，VBVR 六任务共30K训练/600干净测试（去除布局泄漏），RoboTwin-Plan 模拟 Aloha-AgileX 双臂三任务六变体，10K训练、700测试。专家数据是 BFS 符号最短计划加仿真抓放原语、渲染并过规则校验；模型推理只生成视频。规则解析每帧并检查转移；五个 VBVR 任务还要求最短路径。RoboTwin 学习型状态读取器（冻结 DINOv3 加 transformer decoder）预测块位置/夹爪持物，Viterbi 解码再验规则；DINOv3 patch 分类器验视觉缺陷。540条专家视频通过、状态读取器在留出专家视频持物识别99.9%、块定位中位0.6 mm，140条生成视频与人标一致率>95%（非完美真值）。
- §4.2–4.4：标准 SFT（默认 shift 5）四测试平均23.3%，最强先前 S2PD 67.8%，CFT 83.8%（分别 FlowFree 84.4、Sokoban 90.8、VBVR 82.2、RoboTwin 78.0；各 benchmark 专门训练，不是单一通用模型）。Table 1 的 bidirectional 是 s=10，不能混同 Fig.1 标准 SFT 口径。RoboTwin K=8 优于 K=1（73.9 vs 70.1），s=1/5/10 分别2.6/33.3/73.9；CFT 78.0，sample-level RFT 77.9。三随机种子平均（官方模型卡）。Sokoban bidirectional 终态98.2%、严格50.8%，说明只测终帧会掩盖违规。零样本商业模型子集仅20–30并使用宽松规则，不能当作同口径全量榜。
- 补充 C–D：RoboTwin CFT 3,430条成功续段，来自1,258回合，3200更新、全局 batch 3、专家占29%；Wan2.2 5B 全量微调，文本编码器/VAE 冻结。149个可纠正 Sokoban 分歧点上原失败噪声成功替代率1.3→57.0%，32个新噪声平均43.8→67.9%；64%左右失败分歧动作自身仍合法且可解，不等于找到唯一原因。CFT 对同一训练分叉的 RFT 改进不是普适纠错保证：FlowFree-Hard 两者持平52.0，DiT FlowFree-Hard CFT 27.2低于 continued SFT 34.4。FlowFree 外部求解器监督覆盖更多题但末次48.2低于 self-generated 84.4；二轮采集新失败优于只重复原数据。
- 补充 D–F：RoboTwin-Plan 三组域外（各50），K=8 原模型36/18/26%，CFT 降为32/14/18%，视觉缺陷在150例聚合从20.7%升32.0%。表S8 子集 batch=1，5步 causal 每条视频3.9–11.5秒，RoboTwin 子集3.9秒、SSR82.5%（与全量78.0不是同一口径），非每段执行延迟。对比 frontier VLM 50个/测试集的文字动作序列，Claude Opus 5.5 为96–100%，不同输出空间不能直接等价。
- §F 明确指出真实机器人需要将视频转换为动作（例如逆动力学），留待未来；未展示真实闭环执行、关节/末端动作策略、控制频率或硬件验证。

## 对 wiki 的映射

- [ViDecide 详情](../../wiki/entities/paper-videcide.md)：状态转移与终止、CFT 数据采集、规则评估与视频到动作的边界。
