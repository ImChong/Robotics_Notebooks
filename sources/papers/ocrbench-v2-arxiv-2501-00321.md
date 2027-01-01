# OCRBench v2: An Improved Benchmark for Evaluating Large Multimodal Models on Visual Text Localization and Reasoning

- **论文：** https://arxiv.org/abs/2501.00321v3
- **全文：** https://arxiv.org/pdf/2501.00321v3 （52 页，v3 2026-12-30）
- **发表：** NeurIPS 2025 Datasets & Benchmarks Track（原 v2）；2026-12-24 官方发布 v2.2，v3 文档补录新结果。
- **作者：** Ling Fu、Zhebin Kuang、Jiajun Song、Mingxin Huang、Biao Yang、Yuzhe Li、Linghao Zhu、Qidi Luo、Xinyu Wang、Hao Lu、Zhang Li、Guozhi Tang、Bin Shan、Chunhui Lin、Qi Liu、Binghong Wu、Hao Feng、Hao Liu、Can Huang、Jingqun Tang、Wei Chen、Lianwen Jin、Yuliang Liu、Xiang Bai；后两位通讯作者。
- **机构：** 华中科技大学、华南理工大学、阿德莱德大学、字节跳动。
- **官方榜单：** https://99franklin.github.io/ocrbench_v2.2/
- **代码：** https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench_v2_2
- **核对范围：** 通读 52 页 PDF 的正文 §1–7、附录 A.1–15 的技术叙述、公式、统计表与样例提取文本，尤其表 1–9、20–26；原图未逐像素审核，未逐篇延伸核读被引文献。
- **通读：** 已完成

## 关键原文证据

- v2 原版覆盖 23 类任务、31 场景、81 学术数据集、10000 人工校验公开 QA 和 1500 独立标注私有图像；2025 的历史结果不能直接比较 2026 版。
- v2.2 公共部分基于 PolyOCR-Venus 的 v2.1 标注修订，私有使用原标签；使用 6 个前沿模型及 Gemini-3.5-Flash 判官，删除六者都答对的简单题。3210 候选人审后删除 183 歧义/不可修复条目，保留 3027 QA，1543 条修订，23 张英文数学图重渲染（§5.1）。
- 表20：公开 2605 QA / 2467 独立图，EN 1816、CN 789；私有 422 QA / 422 图，EN 297、CN 125。21 英文和 9 中文语言化子任务，8/5 能力（私有中文只有4项，理解项无保留样本）。
- §5.2：数学、分类、开放问答、字符编辑距离、结构化抽取、定位各用任务指标。公共任务等权、私有样本等权，再对有效能力等权汇总。
- 表6–9：GPT-6.3-Astra 85.2/91.4/88.9/94.1（公开英/中、私有英/中）；Gemini-4-Carbon 87.2/91.4/83.6/94.2；Kimi-K3.1-Pro 82.3/85.4/81.6/91.6。都是作者报告的百分点制分数，不是任务成功率或真实机器人能力。
- A.15 表21：14 个模型四分组，三种 judge Pearson 0.9996–0.9999，Spearman 0.9956–1.0000；最大总体分差 1.66 分。表22：200 条盲审样本，100 二元 VQA 完全一致率 97%、Cohen κ .937；100 翻译 0–4 分在 ±1 内一致率 91%、加权 κ .862。两位标注员各审不重叠样本，不能从该设计推导人际一致率。

## Wiki

- [OCRBench v2.2](../../wiki/entities/paper-ocrbench-v2.md)
