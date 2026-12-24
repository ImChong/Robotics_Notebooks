# Seeing Both the Forest and the Trees: Reusing Holistic 3D Priors for Part-Decomposed Generation

- **原文：** [arXiv:2610.21850v1](https://arxiv.org/abs/2610.21850v1) · [PDF](https://arxiv.org/pdf/2610.21850v1)
- **作者：** Yiqun Zhao、Binbin Huang、Haobin Duan、Zibo Zhao、Shenghua Gao（通讯）
- **机构：** 香港大学、Transengram（论文拼写）、腾讯、深圳河套研究院
- **日期：** 2026-10-15；核对 2026-12-24
- **会议信息：** [NeurIPS 2026 官方 Downloads 列表](https://neurips.cc/Downloads/2026) 可见同题论文；项目及论文页脚均注明 NeurIPS 2026。
- **核对范围：** 26 页 v1 原文，正文 §1–5、式1–5、图1–8、表1–3、参考文献、技术附录 A.1–A.6、表4–11、NeurIPS checklist 1–16；非逐篇重读引文。
- **通读：** 已完成
- **代码：** [实际推理实现](../repos/structparts.md)、[项目主页](../sites/structparts.md)

## 原文核查

- §3.1：watertight mesh curvature-aware sample 每点7维（位置、法向、锐边标志），量化到每个活跃 voxel 一个 token，VAE encoder 八层自注意力与交叉注意力，decoder 16 层 self-attention+query cross-attention 得隐式表面场。原生结构化 latent 空间适配是关键，不是直接输出 bbox。
- §3.2：输入图+segmented scaffold (V,F,L)，L 是每个面的 part id。训练为 GT watertight 分件；推理用 Hunyuan3D-2.1 + P3-SAM 预先建 scaffold。按部件 bbox 将表面坐标标准化，局部128³ voxel index 经 bbox 反变换成 whole-object 512³ 坐标；同一 latent 交替以局部 frame 仅部件内注意力、全局 frame 跨部件注意力，图像 DINOv2 cross-attention 每层保留。图2用 GT scaffold/mesh 说明接口，不是端到端输出证据。flow matching z_t=tZ0+(1-t)noise，预测 Z0-noise。
- §3.3：粗 scaffold 可精化；按分割标签重新组合 merge/split，修改部分 latent 重采样、其它保持（论文演示，非公开 CLI）。不是关节、碰撞或拓扑真值约束。
- §4.1/A.1：Partverse-XL 36k objects/240k parts，cuBVH 密闭重网格化、每件24视角，整形 remesh 与 multi-view depth-fusion bake 标签再 GT bbox 过滤。DiT 21层、2048 hidden/16 heads，末6层 8 experts top2，局部128³、全局512³ base θ40000，FlashAttention3；AdamW lr1e-4/WD .01、BF16、clip1，每 part512 tokens，VAE 也微调512；8 H200×4天=768 H200h，40k steps。
- §4.2–3：PartObjaverse-Tiny 200 objects，UID与训练不重叠，但没有统一 taxonomy 禁止宣称类别全新。GT-layout parts 各自归一[-1,1]，CD/F@.05/.10 StructParts .107/.67/.77，released X-Part .114/.63/.75，同预算 X-Part .169/.55/.69。单图预测布局的 assembled shape（整物归一）StructParts .045/.63/.83、released X-Part .043/.65/.83；不能写成所有指标第一，也不能拿 GT layout part-level 替代端到端。released X-Part 约2M闭源对象/128GPU vs 本文约36K/8GPU，资源口径并非计算量倍数。
- 表3：GT相关 ablation full part CD .107、shape .008；GRoPE+part embed .125/.012、GRoPE only .143/.019、LRoPE only .331/.054。这里 shape .008 非表2预测布局 .045。A.2 同预算 per-object FLOPs92.7 vs137.4（含 fwd/bwd，32.5%较低），分配显存82.71GB vs115GB；20k StructParts CD .129 F .64/.76，28k X-Part .169/.55/.69；40k StructParts .107/.67/.77。处理 parts 分别2.56M/3.59M/5.12M；不能当作推理速度。
- A.3 表6：输入 scaffold CD .049、clean output .045，F@.05 都 .63；5% bbox diagonal 几何噪声使 F@.05 .51，20%边界标签破坏整体 F .61，但 GT-layout 对应部件 F@.05 .67→.58（表7），整体指标会藏掉分件错误。粗输入错误可能传递。
- A.4：200 ABO objects（相同输入/whole-shape protocol）CD mean/med .021/.012，F .68/.79 vs released X-Part .023/.013/.68/.80，同预算 .045/.037/.58/.69。六大类中 Animals mean .095 比 released X-Part .040 高而 median .009 vs .013 低，长尾风险。表11 object-level paired bootstrap 10k，StructParts-X-Part CD Δ-.0089 CI[-.0198,+.0009]，F@.05 Δ+.04 CI[+.02,+.06]，F@.10 CI跨0；只有 F@.05 显著，单训练 run 不涵盖跨 seed 波动。
- A.5 20k UltraShape init CD .123、F .64/.77 vs Hunyuan .129/.64/.76；UniPart 仅概念对比无公开代码时不能量化。A.6 资产版权和数据偏差风险；checklist 开源承诺为当时状态，当前发布另核查。研究没有真实机器人、物性标定、关节约束或碰撞闭环。

## 对 wiki 的映射

- [StructParts](../../wiki/entities/paper-structparts.md)
