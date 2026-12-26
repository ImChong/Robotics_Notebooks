# SmolVLA视觉-语言-动作模型的原理与实践

> 来源归档：微信公众号技术解读与本机推理实验（二手资料，非原始论文）

- **标题：** SmolVLA视觉-语言-动作模型的原理与实践
- **公众号 / 作者：** 古月居 / Spgroc
- **发布时间：** 2026-12-26 17:20（文章页元数据标注 Original）
- **类型：** blog
- **原始链接：** <https://mp.weixin.qq.com/s/w_Y3myzaSE4o4nUpyWeX_Q>
- **入库日期：** 2026-12-26
- **核对范围：** 经 Orca 内置浏览器（owner 完成微信验证后）读取页面标题、公众号、作者、发布时间、全文 6 节及参考文献列表；同步直接核对 arXiv API（`2506.01844v1`、`2210.02747v2`、`2303.15343v4`、`2304.13705v1`）、`arXiv:2506.01844v1` HTML 正文、`huggingface/lerobot` 仓库与源码（`modeling_smolvla.py`、`smolvlm_with_expert.py`）及 Hugging Face `lerobot/smolvla_base`（revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`）。未下载主体权重，未复现作者的本机 RTX 5070 Laptop 推理实验。
- **通读：** 已完成
- **版权说明：** 本文为转载/原创公众号技术解读，本归档仅提炼结构化要点与核对结论，不转存原文全文与图片。
- **查重与协作说明：** 该微信文章所引全部 6 项一手资料在主干与开放 PR [#5178](https://github.com/ImChong/Robotics_Notebooks/pull/5178)（补齐 `smolvla_base`、Flow Matching、SigLIP 与 `paper-smolvla.md` 作者勘误）中已覆盖；为避免重复建页与 PR #5178 合并冲突，本次仅补齐该公众号解读归档与一手核对差异记录，并将既有 `paper-smolvla.md` 挂载至 VLA 纵深路线。

## 文章主线（提炼）

1. **问题设定与动作块：** 观测含多路相机图像、本体状态与语言指令；动作块（50 步）联合生成以保证时间连贯性、抑制短时程累计误差，并为异步推理提供执行缓冲。
2. **多模态 token 化：** 图像缩放填充至 512×512，经 SigLIP 编码与 pixel shuffle 折叠空间维后压缩为每帧 64 个视觉 token；本体状态投影为单 token 置于前缀末尾，并用注意力掩码隔离图像/语言 token 反向关注状态；三类 token 送入 SmolVLM2 主干前 16 层。
3. **交错注意力与流匹配动作专家：** 独立动作专家（宽度为 VLM 的 0.75×，约 1 亿参数）用流匹配（10 步欧拉积分）从高斯噪声生成 50 步连续动作块；并与扩散策略对比建模路径差异（线性插值速度场 vs 多步马尔可夫加噪/反向采样）。
4. **训练、数据与异步推理：** 引用 481 个社区数据集（约 22,900 回合 / 1,060 万帧）、AdamW（学习率 `1e-4`）、4 GPU 预训练但允许单卡训练；引用 LIBERO（87.3%）与 SO100 真机（78.3%）成绩，以及异步推理将 Pick-Place 平均完成时间从 13.75 s 降至 9.7 s。
5. **作者本机实验（非官方基准）：** 在 RTX 5070 Laptop（8 GB 显存）加载官方 LIBERO 微调检查点做三组实验：
   - 滑动窗口回放推理（每 10 帧重推 50 步动作块，预测轨迹跟踪实际轨迹并带可预期相位差）；
   - 语言条件对比（同观测与同噪声下更换指令，动作块中后段明显分离）；
   - 端到端推理延迟测量（重复 50 次，单次 50 步动作块中位数约 139 ms、均值约 165 ms，含前后处理）。文章明确标注该数字为本机实测，非官方数据。

## 一手来源核对与差异记录（2026-12-26 实测）

| 项目 | 公众号表述 | 一手来源核对结论 | 核对依据 |
|---|---|---|---|
| **SmolVLA 作者署名（严重错误）** | 参考文献写 `Intelligence N, Black K, et al.`（误混入 π0 / Physical Intelligence 作者） | **错误。** 实为 **Mustafa Shukor** 等 14 人（Dana Aubakirova、Francesco Capuano、…、Thomas Wolf、Remi Cadene），提交于 `2025-06-02` | `export.arxiv.org` API `2506.01844v1` |
| **动作专家交错注意力比例** | 「多数层为交叉注意力层……每隔两层插一个自注意力层」 | **表述偏差。** 源码条件为 `layer_idx % self_attn_every_n_layers == 0` 且 `self_attn_every_n_layers=2`，16 层中偶数层（8 层）走自注意力、奇数层（8 层）走交叉注意力，实为 **1:1 严格交替** | `huggingface/lerobot` `smolvlm_with_expert.py` L129/L456 + `config.json` |
| **训练速度对比语境** | 「预训练速度比 π0 快约四成、显存占用低约六倍」 | **语境略泛化。** 原文 §4.5 表述为 `around 40% faster to train and consumes 6× less memory`，未限定仅指预训练 | `arXiv:2506.01844v1` HTML §4.5 |
| **warmup 步数差异** | 仅提 AdamW、学习率 `1e-4` | 原文 §4.3 为 `100-step warmup`（cosine `1e-4 → 2.5e-6`，`β₁=0.9, β₂=0.95`）；而 `lerobot/smolvla_base` 的 `config.json` 为 `scheduler_warmup_steps=1000`、`scheduler_decay_steps=30000` | `arXiv:2506.01844v1` §4.3 + HF `config.json` |
| **论文自身瑕疵（文章未提）** | 正确采用表中数字（22,900 回合 / 1,060 万帧） | 原文 Table 1 表注误写 `∼10M episodes`；原文流匹配文字目标速度符号与插值式求导相反（现由 `lerobot` 源码 `NOISE_AT_ONE` 约定校准）；旧 `lerobot.async_inference` 已迁移为 `remote_inference` | `arXiv:2506.01844v1` Table 1 + 既有核对 |
| **状态 token 掩码** | 图像与语言 token 不反向关注状态 token | **一致。** `embed_prefix` 中对状态 token 置 `att_masks += [1] * states_seq_len`，注释明确 `image and language inputs do not attend to state or actions` | `modeling_smolvla.py` L680–681 |
| **核心结构与参数** | 4.5 亿参数、16 层主干、0.75× 宽度、512×512、64 视觉 token/帧、50 步 chunk、10 步去噪、481 数据集 | **一致。** HF safetensors 总参数 `450,046,176`（`F32: 3,273,552`、`BF16: 446,772,624`，`906,712,520` B）；`config.json` 与论文 §3.1/Table 1 吻合 | HF API + `config.json` + `arXiv:2506.01844v1` |
| **基准与异步加速数据** | LIBERO 87.3 vs π0 86.0 vs OpenVLA 76.5；SO100 真机 78.3 vs π0 61.7 vs ACT 48.3；异步 9.7 s vs 同步 13.75 s | **一致。** 数字与论文 Table 2–3、Fig. 5b 吻合；需注意论文中真机为分段计分、ACT 为单任务训练 | `arXiv:2506.01844v1` HTML |
| **本机 RTX 5070 Laptop 延迟** | 50 次推理中位数 ~139 ms、均值 ~165 ms | **未独立复现。** 文章已注明为作者本机测试值，非官方论文/文档指标 | 公众号第 5 章 |

## 所引一手资料与开放状态核查（2026-12-26）

| 资料 | 一手链接 / 版本 | 核查状态 |
|---|---|---|
| SmolVLA 论文 | [arXiv:2506.01844v1](https://arxiv.org/abs/2506.01844)（2025-06-02，Mustafa Shukor 等 14 人） | 已核对（库内已有完整归档） |
| Flow Matching 论文 | [arXiv:2210.02747v2](https://arxiv.org/abs/2210.02747)（ICLR 2023，Yaron Lipman 等 5 人） | 已核对（库内已有全文归档） |
| SigLIP 论文 | [arXiv:2303.15343v4](https://arxiv.org/abs/2303.15343)（ICCV 2023，Xiaohua Zhai 等 4 人） | 已核对（PR #5178 补齐全文归档） |
| ACT 论文 | [arXiv:2304.13705v1](https://arxiv.org/abs/2304.13705)（RSS 2023，Tony Z. Zhao 等 4 人） | 已核对（库内已有独立实体页） |
| LeRobot 仓库 | [huggingface/lerobot](https://github.com/huggingface/lerobot)（Apache-2.0，29,691 stars，最近推送 `2026-12-25`） | **已开源** |
| SmolVLA 基座权重 | [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)（revision `5e8d12a6…`，`gated: False`，`license: apache-2.0`） | **已开源（公开非 gated）** |

## 对 wiki / sources 的映射

- [SmolVLA 论文归档](../papers/smolvla_arxiv_2506_01844.md) / [SmolVLA 实体页](../../wiki/entities/paper-smolvla.md)
- [Flow Matching 论文归档](../papers/lipman_flow_matching_arxiv_2210_02747.md) / [流匹配与具身策略](../../wiki/concepts/flow-matching-embodied-policy.md)
- [SigLIP 实体页](../../wiki/entities/paper-rcl-2303-15343-sigmoid-loss-for-language-image-pre-training.md)
- [ACT 实体页](../../wiki/entities/paper-act.md)
- [LeRobot 仓库归档](../repos/lerobot.md) / [LeRobot 实体页](../../wiki/entities/lerobot.md)
