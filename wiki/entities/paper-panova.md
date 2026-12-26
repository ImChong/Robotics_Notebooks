---
type: entity
tags: [paper, world-models, panoramic, diffusion, flow-matching, ke-holdings]
status: complete
updated: 2026-12-25
project_id: panova
arxiv: "2612.26631"
project: https://fyting.github.io/Panova-1.0/
code: https://github.com/fyting/Panova
weights: https://huggingface.co/buaadwxl/Panova
summary: "Panova 1.0 将 FLUX.2-klein-base-9B 适配到 360°×180° ERP，以循环 RoPE/VAE、球面 detail LoRA、分步分区 OPD 提升文本到全景的画质与球面一致性；释放推理与门控 LoRA 权重，非可交互物理世界。"
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-simulation-scene-generation.md
  - paper-panoworld-real-world-panoramic-generation.md
sources:
  - ../../sources/papers/panova_arxiv_2612_26631.md
  - ../../sources/sites/panova.md
  - ../../sources/repos/panova.md
original:
  - ../../sources/papers/panova_arxiv_2612_26631.md
---

# Panova 1.0：全景图像生成基础模型

## 一句话定义

把文字（也可带部分已知 ERP 图像）转为单个视点覆盖 360°×180° 的 2:1 全景图，利用显式球面周期性和针对性蒸馏保留接缝与局部纹理；输出不是 3D 网格、深度或机器人动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ERP | Equirectangular Projection | 等距圆柱投影全景 |
| RoPE | Rotary Positional Embedding | 旋转位置编码 |
| VAE | Variational Autoencoder | 像素与潜变量编码/解码 |
| LoRA | Low-Rank Adaptation | 低秩参数适配 |
| FM | Flow Matching | 连续速度场学习 |
| SR-OPD | Step- and Region-aware On-Policy Distillation | 分步、分区学生轨迹蒸馏 |
| CFG | Classifier-Free Guidance | 无分类器引导 |
| FID | Fréchet Inception Distance | 特征分布距离 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | [arXiv:2612.26631v2](https://arxiv.org/abs/2612.26631v2)，2026-12-18；v1 2026-12-16 |
| 机构 | 贝壳找房（Ke Holdings Inc.） |
| 作者 | Xinliang Wang、Yifeng Shi（通讯）、Mingwei Xing、Weiwei Tan、Zhenjia Li、Jinrang Jia |
| 原文 | 50 页 §1–8，14 图、15 表、29 编号公式、70 篇参考文献；无独立附录 |
| 开放 | MIT 推理代码、门控 adapter/Detailer 权重、2,261 prompt；训练/完整 Panobench 评估/原生 8K 权重未开放 |

## 为什么重要

透视图像生成器默认左右边界不相邻、平面邻域不跨极点。ERP 却把球面平铺：向右转到尽头会回到左侧，极区越靠近顶端越拉伸。直接套普通二维生成模型容易产生接缝、极区错误或不一致纹理。Panova 的工程价值是为全景视觉增强、场景外观候选与后续三维重建提供图像先验；还不能直接生成可碰撞、可重置的机器人环境。

## 流程总览

```mermaid
flowchart TB
  A["1220 万候选 ERP"] --> B["五阶段质量、伪影、去重、标注与分层选样"] --> C["100 万 caption 全景"]
  C --> D["循环 VAE 编码 + 线性 Flow Matching"]
  D --> E["冻结 FLUX.2 9B + 主 LoRA64 + C-RoPE"]
  E --> F["球面 Detail LoRA16 + 噪声门控"]
  G["原始 FLUX 教师，仅训练使用"] --> H["学生轨迹同状态查询，分步/分区 SR-OPD"]
  F --> H --> I["1/2/4/8K 渐进训练"]
  D --> I
  I --> J["50-step Panova"]
  J --> K["区间位移蒸馏 LoRA32：8-step"]
  J --> L["条件图像拼接：in/outpainting"]
  J --> M["4K latent → 单步 Detailer → 8K"]
```

## 核心机制

1. **数据**（§3）：原图 ≥4K、2:1、SHA-256；用上/下/前/后四个 110° 透视图筛掉七类伪影，Qwen3.5-9B 分类器在 1,019 个留出 viewport 上 precision 98.37%、recall 97.73%，按 panorama-ID 划分。Qwen3-VL-Embedding-2B 的 2048D 特征余弦阈值 0.97 去重。按来源和细类内质量/美学分位筛选，平方根分配配额，再 70% 高分/30% 分层抽样。100 万图中室内 79.62%，自然户外 1.89%，不能按均衡室外机器人数据理解。
2. **ERP 几何 baseline**（§4.1）：经度 token 宽度 W 上使前 8/16 高频旋转对整数周期闭合；循环 VAE 横向补宽度 1/8 后裁回；同一速度残差经 yaw 旋转（60/180/300°）和六面 cubemap 重投影，与 FM 相加，两个额外权重各 0.5。冻结预训练 transformer、text encoder、VAE，只更新 LoRA。
3. **Sphere-aware Detail LoRA**（§4.3）：80 个投影层并行主 LoRA64 和 rank16 detail；在低秩空间做残差 3×3 depthwise convolution。左右环绕，上下极点反转纬度并将经度平移 180°，只更新 image token，不改文字 token。门控 $g_D(\sigma)=1-\exp(-((1-\sigma)/0.08)^2)$ 让全噪声阶段抑制细节、高信噪比阶段增强细节。
4. **SR-OPD**（§4.4–4.5）：与普通 noisy ground-truth 蒸馏不同，学生先无梯度自回放至 50-step 中随机一步；原始 FLUX（无球面 RoPE/LoRA）在同一状态给速度场目标。损失以 $g_D$ 及离 seam/pole 距离的动态遮罩加权，边界最外层权重为 0；其训练概率由 0 线性增长至 10%，主体依然是真实 ERP 的 FM。此教师不参与部署。作者主模型 32 H200、global batch128、BF16、AdamW 4e-5、1 epoch。
5. **第二种 OPD 与编辑**（§6）：把 50-step Panova 本身作为新教师，用 CFG4 的多个 Euler 小步累计位移监督学生区间单步速度，冻结已有 LoRA、仅训练 rank32 distill adapter；学生 8 步 CFG1。编辑则将灰色未知区域的参考图循环编码，与完整随机 latent 拼接（用 T 轴区分），联合去噪完整 ERP，已知像素不是强制不变。4K→8K Detailer 从 30-step teacher 蒸馏单步残差，不是原生 8K 生成或真实细节恢复。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as scripts/infer_panova_8step_opd.sh
  participant P as infer/panorama_t2i.py
  participant C as infer/common.py
  participant F as Flux2KleinPipeline
  participant E as circular.py / erp_branch.py
  participant V as strip_decode.py / VAE
  S->>P: JSONL、配置、主权重与蒸馏权重
  P->>C: resolve_erp_size / load_flux_pipe
  C->>F: load_adapter + attach_erp_detail + load_distill_lora
  P->>V: install_strip_decode
  P->>C: inference_circular + wrap_erp_forward
  P->>F: prompt、seed、H/W、8 step、CFG1
  loop Euler denoising
    F->>E: 位置 ID、步长、image token grid
    E-->>F: C-RoPE 与门控球面 detail 更新
  end
  F->>V: 反 patch / VAE 循环 padding 解码裁剪
  V-->>P: RGB ERP
  P-->>S: prompt_id/seed_N.png
```

50-step 切换 `scripts/infer_panova.sh` / `skip_distill=true`；编辑走 `infer/edit_panorama.py` 的独立 `sample_edit()`，4K→8K 走 `infer/panorama_t2i_8k.py` 三个子进程。主流程与源码对齐，未执行门控模型下载或 GPU 推理。

## 全景生成与蒸馏评测对比

Panobench 区分 8 项目标、11 指标：2,261 条 prompt（6 组）、185 条细粒度生成提示对应 543 个 QA；非所有指标使用同一组样例/种子。Full ERP 用语义与接缝，Random20 用画质/多样性，Horizon8 用美学/FID，Horizon4 用 style（四视图最大值，认可一方向不等于全周）。多样性先聚合 viewport 再算距离，避免只转 yaw 即被统计为新内容。§5.2 还验证纹理抹平可同时让两种 seam score 变好，因此不能只优化接缝分数。

| Table 11 指标（4K Panova，其他模型默认原生分辨率，之后统一评价输入） | Panova | 对照与边界 |
|---|---:|---|
| 图文 Qwen-T-ERP ↑ | 0.7394 | 六模型最高 |
| VQA ↑ | 92.63% | 六模型最高，VLM 回答加人工核对，不是机器人成功率 |
| Style Control ↑ | 85.40 | DiT360 58.01 |
| Q-ReAlign-Lite / Q-Align ↑ | 0.9183 / 4.5413 | 六模型最高 |
| HPSv3++ ↑ | 12.5789 | DiT360 12.5686，提示条件美学代理 |
| Cyclic-DS / RGB-L1 ↓ | 0.8337 / 0.0225 | 第三/第四，PAR 0.6807 / 0.0152 更低 |
| DINO / IS ↑ | 0.1425 / 1.2207 | IS 最低，跨 seed 变化有限 |
| Horizon8-FID ↓ | 24.21 | DiT360 17.37，Matterport3D 参考分布 |

- **消融 Table 12**：50k 训练子集、1K、10 epoch、8 A100；主 baseline 到 Detail+SR-OPD，画质 0.7064→0.7140，美学 10.819→11.191，G1 0.7927→0.7845；仅 SR-OPD 的 G1 0.7670 最低，联合方案不保证每项最优。
- **少步 Table 13**：单 H200 / batch1 / 4K / DiT+VAE decode（不含 VAE encode），Teacher-50 409.9 s、直接 Teacher-8 68.5 s、Student-8 37.9 s（10.8×）；CFG4→1，画质 0.9033→0.8992，美学 12.521→11.901，文本 0.7675→0.7478，时间/指标均为论文作者报告。
- **编辑 Table 14**：已知区域 inpaint PSNR 35.541、SSIM 0.9819；outpaint 29.126、0.9507，评价的是保留区域，不是补全真实未知世界。Table 15 8K Detailer 对 Lanczos 画质 0.95735→0.96786。

## 结论

Panova 是生成单视点球面外观的强模型，适合把全景图纳入空间智能的感知数据和外观合成流程，但不能单凭图片质量完成机器人世界建模。

- ERP 环绕、极点处理和投影残差约束是结构性差异，不只是扩大二维生成分辨率。
- SR-OPD 与 Detail LoRA 保留球面结构同时借用预训练细节；不同于独立 50→8 步蒸馏。
- 用语义、视口质量、接缝、分布和多样性多指标共同评估，不能将 6/11 第一理解为全面胜出。
- 实机使用应先做已知相机标定、度量深度/多视图一致性、可通行与碰撞验证；生成图像未知区域是视觉假设，不是安全地图。

## 工程实践

| 任务 | 输入 → 输出 / 边界 |
|---|---|
| 文生全景 | prompt/seed/分辨率 → RGB 1024×512、2048×1024、4096×2048；50 steps CFG4 或 8 steps CFG1 |
| 全景补全 | 已有 2:1 ERP、文本、cube face/front right back left 或 mask → 新完整 ERP；未知区 RGB128，已知区域仍共同去噪 |
| 细节增强 | 原始 VAE latent `[1,32,256,512]` → `[1,32,512,1024]` → 8192×4096；HFF0.7、guidance1 |
| 硬件 | README 4K 约 47GB allocated；Detailer 约 12GB；8K strip decode 118.25GB allocated / 127.80GB reserved，不应期待 RTX3070 8GB 直接运行 |

复现入口：`CUDA_VISIBLE_DEVICES=0 bash scripts/infer_panova_8step_opd.sh --jobs examples/prompts_t2i.jsonl --out outputs/panova_8step_opd --resolution 2k`（需门控基座 + `weights/panova`、`weights/panova_8step_opd`）。训练代码未发布。8K 串联脚本的 `latent_save_path` 与核对日上游 Diffusers `Flux2KleinPipeline.__call__` 参数不符，需确认作者环境/修补后再做端到端验证；见[源码归档](../../sources/repos/panova.md)。

## 局限与风险

- 论文报告原生 8K 训练但公开权重说明仅支持 1K/2K/4K；8K 展示不能证明原生 8K 权重当前开放。
- HF 模型元数据公开，权重文件为自动门控、未下载；MIT 只覆盖仓库代码，base 非商业许可，Panova 权重许可元数据为 other，商用前须核对实际条款。
- 无百万训练集、完整评分代码、QA 题发布；结果仅为作者报告，未独立复现。单视点静态 RGB 无相机平移视差、度量3D、可交互动力学与控制频率。
- 与 [PanoWorld](paper-panoworld-real-world-panoramic-generation.md)（arXiv:2607.09661）区别：Panova 合成静态单中心全景，后者研究相机轨迹条件的时序全景视频，不能互换。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md) — 静态图像先验与动作条件未来预测的边界。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md) — 从全景外观到度量几何、碰撞、任务验收。
- [PanoWorld](paper-panoworld-real-world-panoramic-generation.md) — 轨迹可控全景视频对照。

## 推荐继续阅读

- [DiT360](https://openaccess.thecvf.com/content/CVPR2026/papers/Feng_DiT360_High-Fidelity_Panoramic_Image_Generation_via_Hybrid_Training_CVPR_2026_paper.pdf) — yaw/cubemap 约束。
- [Flow Matching](https://arxiv.org/abs/2210.02747) — 速度场建模。
- [HunyuanWorld 1.0](https://arxiv.org/abs/2507.21809) — 从图像到可探索 3D 的不同任务。

## 参考来源

- [完整论文归档](../../sources/papers/panova_arxiv_2612_26631.md)
- [官方项目页归档](../../sources/sites/panova.md)
- [官方源码及模型归档](../../sources/repos/panova.md)
