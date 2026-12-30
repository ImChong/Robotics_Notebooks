# Time Travel Engine: Ordered Temporal Geometry Enables Era-Level Historical Steering in Large Language Models

- **原文：** <https://aclanthology.org/2026.findings-emnlp.417.pdf>
- **出版：** [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.417/)，Findings of EMNLP 2026，pp.8786–8812，DOI 10.18653/2026.findings-emnlp.417
- **作者：** Jingmin An、Wei Liu、Qian Wang、Fang Fang
- **机构：** 北京大学、浙江大学
- **代码：** <https://github.com/LilTiger/Time-Travel-Engine>
- **通读：** 已完成
- **核对范围：** ACL 正式 PDF 共27页（3,229,331字节），正文、附录A.1–A.16、表1–36、公式、图注和参考文献；未逐条打开引用工作，未执行GPU推理。
- **入库日期：** 2026-12-30

## 方法

六 decoder 模型，中英文各四广义时代。英文450–1150、1150–1500、1500–1700、1700至今；中文12世纪BC–3世纪AD、4–12世纪AD、13–20世纪初、20世纪初至今。对应序数0–3非同步日历。CAA 同任务不同 era charter，最终回答首128隐藏状态平均（忽略思考、prompt），Old/Middle 每6 token 检测三次风格漂移，Modern 差向量；历史真实文本非重叠128-token片段，短片段删除。EnsCAA α=.6、EnsCMP α=.7，PCA曲线局部插值。分离探针与干预：80/20激活划分、每语10 ontology items、联合 Fisher×probe 与 LPDR增益/损失惩罚（.25，阈值.03），五层固定，剂量 λ=.05–.15。PCA风格k=5、MLP AE瓶颈5（训练100epoch，latent优化200步）；四锚点正交 Procrustes。

## 实验和证据边界

Qwen2.5-14B Base 的 Mantel中 .341/英 .602；严格聚类 ∆BIC172/564.2，阶梯14.9/−4.3。六模型12/12正相关，11/12优于严格聚类，5/12优于阶梯。留出十年代总体相关 .566（p<.001,I²48.1%），中文.686/英文.416，5/12 BH校正后显著。200配对语义样本五折12/12正序，严格单项四时代单调比例中文较低，删除显性标记后92/9600标签变更。对固定 Qwen 主模型，FLR .338→.260、PR .362→.607（表11/12）；对齐跨语言 .701→.196、.146→.371（表19/21）。去风格 EnsCMP .172→.179、.737→.763（表14–17），非线性平均PR .281 vs PCA .289（表13）。生成中间坐标分类是软证据，不是日期回归；英语t=.5 Old .341，t=1.5 Middle .343，中文变化较弱。80/20语料留出归一化PPL同代/异代中文.476/.652、英文.367/.678；未干预PPL反而更低。

来源配对1536组、180查询/模型，TTE在Qwen2.5对提示、3-shot、RAG的TLO提升，Qwen3混合或不显著且NLL增加。Base adapter之外TLO+.425，Thinking−.292，PR未整体改善。盲审120对43/44/33，两个judge一致率.667 κ=.490；无总体偏好。875条件范数最大/p99中位1.009、p95 1.078、最大1.252，108输出p95/p99截断PR .448→.543/.563、FLR .070→.061/.048。SAE 4096特征50轮前50，两个Qwen3 WK-PR/XL-PR为0；随机初始化也可得FLR0/PR1但不连贯，mBERT probe1/PR.017。最后一节附录披露单 Apple Silicon 512GB unified，约344 accelerator-hours。文本样本不保证史实，跨语言输出可能切换，存在安全/偏见风险；外部史料及质量独立验证必要。没有机器人实验。

- [源码归档](../repos/time-travel-engine.md)
