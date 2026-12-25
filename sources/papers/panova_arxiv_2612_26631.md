# Panova 1.0: A Foundation Model for Panoramic Image Generation

- **类型：** paper / full-sphere image generation
- **原文：** [arXiv:2612.26631v2](https://arxiv.org/abs/2612.26631v2) · [PDF](https://arxiv.org/pdf/2612.26631v2)
- **作者：** Xinliang Wang、Yifeng Shi（通讯）、Mingwei Xing、Weiwei Tan、Zhenjia Li、Jinrang Jia
- **机构：** 贝壳找房（Ke Holdings Inc.）
- **日期：** 2026-12-16 v1，2026-12-18 v2
- **项目页：** <https://fyting.github.io/Panova-1.0/>
- **代码：** <https://github.com/fyting/Panova>
- **权重：** <https://huggingface.co/buaadwxl/Panova>（需同意访问条件）
- **核对范围：** arXiv v2 50 页，摘要、§1–8、Fig.1–14、Table 1–15、公式 (1)–(29)、参考文献 1–70；无独立附录。PDF SHA-256 `5a063e8f09035dc4afd83cfce6d9f2e202512e6ad8a4471ee75f514851dc10bb`。项目页另有 51 页 PDF（SHA-256 `bd341c8341c3b194bb87774dadd9db396078580322f2949671a2e58d49d24089`），对齐全文文本后主体机制、关键表格一致，排版及首页摘要链接有差异；以 arXiv v2 为准。
- **通读：** 已完成

## 核心摘录（归纳，非原文复制）

### 1. §3、Fig.2–3 / Table 1：大规模 ERP 数据

12,201,444 个候选经文件质量/哈希、110° 上下前后畸变筛查、视觉去重、语义标注、分层质量筛选，选出 100 万幅 ≥4K 的实拍或渲染全景。室内占 79.62%，自然户外仅 1.89%；质量与美学按来源/细分类内分位筛选并按平方根配额分层抽样。未见训练集开放。

- **对 wiki 的映射：** [Panova](../../wiki/entities/paper-panova.md) 数据管线。

### 2. §4、Fig.4 / Table 2、12：球面适配与局部细节

固定 FLUX.2-klein-base-9B/VAE/文本编码器，主 LoRA rank64 与 detail rank16；经度前八对 RoPE 频率量化为整周期，VAE 横向循环 padding 1/8，流匹配附加 yaw/cubemap 残差损失（各 0.5）。Detail 分支为低秩空间 3×3 depthwise convolution，过极点翻转并平移半周，噪声门控 tau=0.08。SR-OPD 在 student 自身轨迹上，以原始 FLUX 教师预测速度，按噪声阶段与接缝/极区距离抑制教师信号；与真实全景 FM 概率混合（最大 10%）。1K→2K→4K→8K，32 H200、全局 batch128、BF16、1 epoch（§7.1）。

- **对 wiki 的映射：** [Panova](../../wiki/entities/paper-panova.md) 机制及训练图。

### 3. §5、§7.1–7.2 / Table 11–12：评测不能只看接缝

Panobench 6 个 prompt set 共 2,261 条、185 生成 prompt/543 QA 题；8 项评估目标、11 个指标，分别采用 ERP、Random20、Horizon8、Horizon4。Panova 在原生 4K、50 step、CFG4 下报告图文 0.7394、VQA 92.63%、style 85.40、Q-ReAlign 0.9183；领先 6/11，G1 0.8337 第三，G2 0.0225 第四，FID 24.21 不最佳，IS 1.2207 最低。不同模型原生分辨率未强制相同；平滑接缝可降低指标而损失纹理，FID 受 Matterport3D 分布影响。消融在 50k/1K/10 epoch/8 A100 进行，联合分支的质量 0.7064→0.7140、HPS 10.819→11.191，但语义与多样性略降。

- **对 wiki 的映射：** [Panova](../../wiki/entities/paper-panova.md) 指标与诊断；[生成式世界模型](../../wiki/methods/generative-world-models.md)。

### 4. §6、§7.3 / Table 13–15：生成模式与局限

50-step Panova 为新教师，冻结已有两组 LoRA，仅训练 rank32 蒸馏 LoRA，使 student 在自身 8-step 轨迹匹配教师区间累计位移；单 H200 batch1 的 4K DiT+VAE decode 409.9→37.9 s（10.8×，CFG4→1，非端到端服务延迟）。编辑通过前/右/后/左立方体面已知/未知区域构造灰色填充参考，target 与 reference token 拼接，推理生成整幅 ERP。Detailer（约 192M）单步残差补 8K，非像素原样复原；已知区域 PSNR/SSIM 仅衡量保留、非未知区域真实性。论文报告原生 8K 训练，当前发布原生权重仅 1K/2K/4K，8K 为 Detailer 路径。

- **对 wiki 的映射：** [Panova](../../wiki/entities/paper-panova.md)、[仿真场景生成](../../wiki/methods/robot-simulation-scene-generation.md)。

## 开放核对

- [官方项目页归档](../sites/panova.md)；[代码与权重归档](../repos/panova.md)。作者报告，未运行 GPU 推理或重现评测。公开推理代码不等于训练集、原生 8K 权重或完整评估管线开放。
