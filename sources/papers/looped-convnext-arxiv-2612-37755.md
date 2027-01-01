# ConvNets Beat Transformers in Parameter-Matched Looped Vision Models

- **论文：** https://arxiv.org/abs/2612.37755v1
- **全文：** https://arxiv.org/pdf/2612.37755v1
- **作者：** Chaohao Yang、Jin Hong Moon、Anand Bhattad（Yang 与 Bhattad 同等贡献）
- **机构：** 约翰霍普金斯大学（Johns Hopkins University）
- **发布日期：** 2026-12-22（arXiv v1）
- **项目页：** https://looped-convnext.github.io/
- **官方代码：** https://github.com/LouisCroix/looped-convnext
- **通读：** 已完成
- **核读范围：** v1 30 页正文 §1–6、附录 A–H、表 1–17、图注与可提取图中文字、参考文献目录。图像样例未逐像素复核；原论文引用的其它论文并非本次逐篇通读范围。源码与权重另归档。

## 原文证据（作者报告）

### §3：分 stage 共享参数

设每 stage 有 d_s 个独立块、r_s 次顺序重复，执行深度 e_s=d_s*r_s。下采样仅在 stage 开始执行一次，同权重的一整组块依次重复（ABCABCABC），各 stage 不共享。式 (3) 单块参数 p(C)=8C²+65C，式 (4) 单块计算 f(H,W,C)=HW(8C²+49C)，一 MAC 记作一 FLOP；式 (5) 总参数依赖 d，计算依赖 e。共享不减少同展开深度下反传所需的激活数量/大小。

表1：Tiny 四 stage 宽度96/192/384/768、网格56²/28²/14²/7²、每块参数0.08/0.31/1.20/4.77M，计算0.25/0.24/0.23/0.23G。末级单块约首级60倍参数，计算相近。LC-11.9 d=(3,3,3,1)、r=(1,1,3,3)、e=(3,3,9,3)，11.87M/4.46G vs 标准 Tiny 28.64M/4.46G。

### §4.1 与附录 A/B/D/E/F/G：分类、效率与稳定性

- 表2：ImageNet-1K 50K 验证图、224²、300 epoch，从头训练。11.87M LC-U1–U6 vs 11.40M ViT-5（6 blocks、384D、6heads、16² patch、4 registers，full 或只循环中间四块）。LC 79.62/81.01/81.26/81.53/81.46/81.55%，最强对应 ViT 75.35/77.79/78.90/79.25/79.47/79.50%。LC-U4 9.75G vs ViT-middle6 10.11G，+2.03pp；U4 比 U6 少0.02pp，省32.9% forward FLOPs。全块重复的 ViT 三次78.86%→六次73.19%。同 r 不代表同展开块数。附录 B 表9：ConvNeXt/ViT 总 batch 4096/1024、peak LR .004/.0005、训练 crop/DropPath/EMA 配方各异；验证 crop ratio .875/1.0；非只更换算子。
- 表3/4：三对等 FLOPs 对照更多独立块更优。LC-P 9.46M、stage3 1×9、79.89%，LC-11.9 11.87M、3×3、80.95%，均4.46G（表值差1.06pp；引言另写1.08pp，按表值）。与普通同参数 ConvNeXt 比是更多计算换精度，例如 LC-A 76.37% vs Atto 76.2%，8倍 FLOPs；LC-F 79.14% vs Femto78.0%，5.6倍 FLOPs。附录表8 LC-F79.26与正文79.14、表13 LC-N82.11与正文82.17不同，不合成统一结果。
- 表7：保持公开 FCMAE 预训练参数，微调及推理加入循环，Atto +0.64pp（600epoch），Tiny +0.31pp（300epoch）；Nano 全stage×2 81.89%，只复用后两级82.12% vs 81.9%公开参考，少14.3% forward FLOPs（两个循环方案之间），仍需额外微调。
- 附录 D 表11/12：1,200张形状-纹理冲突图，LC-U2–U5 shape bias28/31/30/29%，middle-loop ViT34/40/40/41%；视野扩大不等于增强形状偏好。10K图模糊/像素化/噪声 ViT 保留更多准确率，错位 patch 丢弃 LC89% vs ViT61%（相对各自干净图准确率），非所有 OOD 优势。附录 E 视觉特征通道差异及 CSI 同时改变训练方式/深度，不能独立归因于共享。
- 附录 F：训练计算估计为3*N*epochs*forward-FLOPs，排除 optimizer/验证/EMA；非实测 GPU 小时。LC-11.9 对 ViT FLOP 比4.46/10.11≈44%，是同 batch 有效算力吞吐盈亏平衡值。每 pass 都有激活访存，kernel 效率不同。
- 附录 G：冻结 LC-A 最后 checkpoint stage3 六次→五次，76.314%→76.276%，4.40G→3.93G，少10.7%；非训练期间最高准确率。LC-U4 推理各 stage 额外两次反而掉1.88pp，stage1/3单独额外两次分别掉0.49/0.29pp；相对更新数值下降不证明固定点收敛。

### §4.2/5 与附录 C：自监督和空间读出

表5/10：DINOv1 从头训练300epoch（同recipe、Atto原生宽度 vs ViT-5 192D，六 pass）；EMA teacher、student 十 crop、teacher 两 global crops，冻结后以标签做20-NN（温度.07）及线性探针。去头骨干3.39M/3.74M，3.10G/5.04G，20-NN67.72%/66.66%，linear70.59%/66.81%。同 checkpoint 七pass 67.95%，八pass接近六次，ViT八次掉18.3pp。6与8 pass PCA分区在所选样本 IoU 89.0% vs 81.1%，非有标签 segmentation IoU。

Fig9 理论感受野沿7×7 depthwise 路径（不计 GRN 全空间共享归一化），Atto首stage两blocks×1/3/6覆盖中心13²/37²/整56² grid；有效感受野按输入梯度半质量实际测量，DINO末pass stage3 10.8%、stage4 25.2%、ViT patch18.0%（100图，一模型/家族）。Fig5/6与附录C：PCA foreground候选、原高维向量 Euclidean一对一匹配及空间抑制；八图六拟合两held-out，两套读出（mask stage3×4后stage4×1；color stage3×6后stage4×3），多尺度/滑窗/镜像；人工选图/AI标点、剪影有失败，未有严格全量部件定位对照。

### §4.3/5.3 与附录 H：类条件图像生成

- 表6：ImageNet256 latent flow matching，AdamW、batch256、lr1e-4、EMA.9999、800K updates，一次训练/模型，共用seed/数据顺序（3-block hourglass SiT 初次发散，启用QK normalization重启）。16²单网格3×4：约104M/69G，SiT FID50K21.86/5.11（无/有CFG），ConvNeXt22.34/5.19，SiT略优，6×4同样略优。
- Hourglass 同32²→16²→8²→16²→32²布局，只在8²循环；ConvNeXt3×4 103.53M、18.28G、18.93/3.80 vs SiT3×4 100.10M、19.53G、24.85/4.91；vs SiT6×4 103.71M、19.79G、24.97/4.67 为近参数最佳hourglass对照。250-step SDE、50K图、统一w=1.75（项目README明确条件）。各组 ConvNeXt precision 高，SiT recall较高、sFID较低。
- 表16：3×8 保持103.53M，28.47G、FID16.90/3.75，较3×4每求值+55.7%计算；同训练迭代提升，但相对总计算相近（8-pass500K vs4-pass800K）四次更好。iterations×forward-FLOPs 是估算。
- 表17：450K同训练时长，未经中间监督的3/4 pass guided FID-10K49.68（4/4为6.97），加随机早期 exit flow-matching loss 后7.22（4/4为6.98）。800K baseline vs850K exit 模型，后者缩至3次时18.28→15.74G(-13.9%)、6.19→6.51（guided），无CFG 24.07→27.40。与表6不同，这是10K、50-step ODE，不是50K、250-step SDE。减的是每次 denoiser 内部计算，非去噪时间步。

## Wiki

- [Looped ConvNeXt](../../wiki/entities/paper-looped-convnext.md)
