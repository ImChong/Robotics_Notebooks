# 机器学习的 14 个关键假设，一篇讲明白！

> 来源归档（blog / 微信公众号 · Datawhale；**提炼而非转载全文**）

- **标题：** 机器学习的 14 个关键假设，一篇讲明白！
- **类型：** blog（科普综述 / 理论地图；二次综合资料）
- **公众号：** Datawhale（专栏标签：Datawhale干货）
- **作者：** 赵志民（Datawhale 成员、加拿大皇后大学博士；也是文末推荐仓库 [`datawhalechina/key-book`](../repos/datawhale-key-book.md) 的联合主编之一）
- **原始链接：** <https://mp.weixin.qq.com/s/CEboFh0OKY5pJPwtcZr-CA>
- **发布时间：** 2026-12-27 20:41（页面显示 `Dec 27, 2026, 8:41 PM`）
- **入库日期：** 2026-12-28
- **抓取方式：** Orca 内置浏览器直接打开读取全文与文末 62 条引用链接（未触发验证页）
- **一句话说明：** 以“五个追问”串联现代机器学习的 **14 个关键假设**（流形、表达能力、归纳偏置、懒惰学习/NTK、平坦极小值、良性过拟合、延迟泛化/Grokking、幂律缩放、通用方法终将胜出、阈值能力、线性表示、柏拉图表示、叠加、彩票），并在结语补充 Zahavy (2026) 的“LLM 跳不过去 / 溯因缺口”立场与周志华《机器学习理论导引》伴读仓库 `key-book`。

- **通读：** 已完成
- **核对范围：** 已通过 Orca 内置浏览器通读公众号原文全文（含五个章节、14 个假设正文、结语及文末 62 条引用链接）；并完成关键一手资料定点核验（34 条 arXiv 链接的题录/作者/日期、5 篇核心 arXiv 论文摘要、ICML 2026 Poster 67091 摘要、[`datawhalechina/key-book`](../repos/datawhale-key-book.md) 仓库元信息/README/LICENSE，以及站内既有全文归档 [Kaplan et al. 2020](../papers/kaplan_scaling_laws_arxiv_2001_08361.md) 与 [Sutton 2019](sutton_bitter_lesson.md)）。**未**逐篇重读 62 条参考文献的全文，本文归类为二次科普综述，不替代任何单篇论文全文核对。

## 五个追问与 14 个关键假设框架（摘要归纳）

| 追问板块 | 假设 | 原文引用的关键文献 | 核心论点与反例/边界 |
|---|---|---|---|
| 一、问题本身长什么样 | 1. 流形假设（Manifold Hypothesis） | Isomap `[3]`、LLE `[4]`、Pope et al. 2021 `[5]`、Tempczyk et al. 2022 `[6]`、Fefferman et al. 2016 `[7]`、Brown et al. 2023 `[8]`、Kiani et al. 2024 `[9]` | 高维数据多集中在低维非线性流形附近；现实更像多个分离低维结构，且最坏情况下学习仍可能困难 |
| 二、网络到底能做什么 | 2. 表达能力假设（Expressivity Hypothesis） | Cybenko 1989 `[10]`、Hornik et al. 1989 `[11]`、Hanin 2019 `[12]`、Telgarsky 2016 `[13]`、Eldan & Shamir 2016 `[14]` | 通用逼近仅证“存在解”，不保证优化可达、所需规模或泛化 |
| 二、网络到底能做什么 | 3. 归纳偏置假设（Inductive Bias Hypothesis） | Wolpert 1996 `[15]`、Wolpert & Macready 1997 `[16]`、Goldblum et al. 2024 `[17]`、Sterkenburg & Grünwald 2021 `[18]` | 由没有免费午餐定理（NFL）引出：架构即先验；真实世界非均匀问题分布，关键是偏置与领域匹配 |
| 三、网络是怎么学会的 | 4. 懒惰学习假设（Lazy Learning / NTK Regime） | Jacot et al. 2018 `[19]`、Du et al. 2018 `[20]`、Lee et al. 2019 `[21]`、Geiger et al. 2020 `[22]`、Vyas et al. 2023 `[23]` | 无限宽极限下近似线性核训练，但真实有限宽深网会持续进行特征学习，贴合度有限 |
| 三、网络是怎么学会的 | 5. 平坦极小值假设（Flat Minima Hypothesis） | Hochreiter & Schmidhuber 1994 `[24]`、Keskar et al. 2016 `[25]`、Foret et al. 2021 `[26]`、Dziugaite & Roy 2017 `[27]`、Dinh et al. 2017 `[28]` | 平坦区域泛化通常更好（催生 SAM），但 Dinh et al. 证明 ReLU 网络重参数化可改变平坦度，定义非坐标不变 |
| 三、网络是怎么学会的 | 6. 良性过拟合假设（Benign Overfitting Hypothesis） | Belkin et al. 2019 `[29]`、Nakkiran et al. 2019 `[30]`、Bartlett et al. 2020 `[31]` | 过参数化越过插值阈值后可能出现双重下降；但发生条件依赖数据、架构与优化器，缺统一理论 |
| 三、网络是怎么学会的 | 7. 延迟泛化假设（Delayed Generalization / Grokking） | Power et al. 2022 `[32]`、Nanda et al. 2023 `[33]` | 训练集完全记忆后长时间停滞，随后测试准确率突然跃升；挑战早停直觉，可能与权重衰减及内部电路成形有关 |
| 四、规模变大之后会发生什么 | 8. 幂律缩放假设（Power-Law Scaling Hypothesis） | Kaplan et al. 2020 `[34]`、Hoffmann et al. 2022 `[35]`、Gopher `[36]`、Muennighoff et al. 2023 `[37]` | 交叉熵损失随算力/数据/参数呈平滑幂律；Chinchilla 修正为模型与数据等比例扩展（约 20 token/参数）；不直接预测推理/安全/下游突变 |
| 四、规模变大之后会发生什么 | 9. 通用方法终将胜出假设（Generality Wins / Bitter Lesson） | Sutton 2019 `[38]`、AlphaZero `[39]`、AlexNet 2012 `[40]`、Chollet 2019 `[41]` | 历史规律而非数学定理；Chollet 批评将其视作对未来的必然保证 |
| 四、规模变大之后会发生什么 | 10. 阈值能力假设（Threshold Capabilities / Emergent Abilities） | Wei et al. 2022 `[42]`、Schaeffer et al. 2023 `[43]`、Jason Wei 博客回应 `[44]` | 某些离散指标下出现阶跃；Schaeffer 等质疑部分突变源自非连续指标，争论未结 |
| 五、网络在内部到底建起了什么 | 11. 线性表示假设（Linear Representation Hypothesis） | Word2Vec `[45]`、Park et al. 2023 `[46]`、Alain & Bengio 2016 `[47]`、Zou et al. 2023 `[48]`、Engels et al. 2024 `[49]`、Csordás et al. 2024 `[50]` | 语义概念常呈固定方向（支撑探针与 steering），但存在圆环/非线性反例 |
| 五、网络在内部到底建起了什么 | 12. 柏拉图表示假设（Platonic Representation Hypothesis） | Huh et al. 2024 `[51]`、Bangachev et al. 2026 `[52]` | 跨架构/模态的大模型表示几何趋同；2026 年研究指出对齐可能源于各自逼近线性结构 |
| 五、网络在内部到底建起了什么 | 13. 叠加假设（Superposition Hypothesis） | Elhage et al. 2022 `[53]`、Anthropic 2023 `[54]`、Anthropic 2024 `[55]`、Cho et al. 2025 `[56]` | 稀疏特征共享方向解释多义神经元与对抗样本；SAE 拆解忠实性仍存疑 |
| 五、网络在内部到底建起了什么 | 14. 彩票假设（Lottery Ticket Hypothesis） | Frankle & Carbin 2019 `[57]`、Frankle et al. 2020 `[58]`、Morcos et al. 2019 `[59]`、Malach et al. 2020 `[60]` | 稠密随机网内存在保留初值即可单独训成的稀疏子网；寻券成本高，在大模型下未干净成立 |

### 结语延伸（非 14 项编号内）

- **“LLM 跳不过去”立场假设（Zahavy 2026 `[61]`）：** 援引 ICML 2026 立场论文，认为 LLM 掌握归纳、逼近演绎，但缺乏溯因（abduction）与物理世界接触。
- **Yann LeCun 观点：** 文内提及图灵奖得主、AMI Labs 联合创始人 Yann LeCun 对博士生不要把全部筹码押在当前 LLM 路线上的看法（属二手转述观点，不作事实定论）。
- **延伸阅读与伴读仓库：** 推荐周志华等《机器学习理论导引》（又称“宝箱书”）及 Datawhale 辅助伴读仓库 [`datawhalechina/key-book`](../repos/datawhale-key-book.md) `[62]`。

## 一手来源定点核验与纠偏

本次 ingest 核验了公众号文内全部 **34 条 arXiv 链接**（均 HTTP 可达，题录/作者/日期与文内引用一致），并重点核对以下 6 处一手摘要与元信息：

1. **Chinchilla 对比口径（`[35]` [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)）：**
   - 公众号写：“70B 参数的 Chinchilla，在论文报告的相同训练预算和一系列基准上，就击败了 280B 的 Gopher 和 GPT-3”。
   - **一手摘要核对：** **Gopher 为 280B，GPT-3 为 175B**（不是 280B）；Chinchilla 使用与 **Gopher 相同**的训练计算预算（数据量为 4×），同时优于 Gopher (280B)、GPT-3 (175B)、Jurassic-1 (178B) 和 Megatron-Turing NLG (530B)。
2. **2026 表示对齐论文（`[52]` [arXiv:2605.28870](https://arxiv.org/abs/2605.28870)）：**
   - 实为 **Bangachev, Bresler, Polyanskiy (2026-05-22)**，*Representation Alignment Rests on Linear Structure*。
   - **核对补充：** 一手摘要提出信号/偏置/噪声三分框架：认为柏拉图对齐源自线性表示假设（稀疏 SAE 特征比稠密表示对齐更强），中心化与归一化缓解架构偏置，有限样本噪声与词频强正相关——比公众号“只是在逼近线性结构”的概括更具体。
3. **SAE 忠实性研究（`[56]` [arXiv:2506.17673](https://arxiv.org/abs/2506.17673)）：**
   - 实为 **Cho et al. (2025-06-21)**，*FaithfulSAE: Towards Capturing Faithful Features with Sparse Autoencoders without External Dataset Dependencies*。摘要指出在外部 OOD 数据集上训练 SAE 可能产生“Fake Features”，提出在模型自身合成数据上训练以降低伪特征比例（7 个模型中 5 个更低）。
4. **“LLM 跳不过去”立场论文（`[61]` [ICML 2026 Poster 67091](https://icml.cc/virtual/2026/poster/67091)）：**
   - 实为 **Tom Zahavy**，*Position: LLMs can't jump*（ICML 2026 Position Paper Poster，Thu Jul 9, 2026，OpenReview `klU4737opt`）。
   - **一手摘要核对：** 以爱因斯坦致索洛文（Maurice Solovine）的信为框架，指出 LLM 擅长归纳、正在攻克演绎，但结构上缺少溯因（abduction）；将“把仿真翻译为形式公理”界定为人工科学发明的关键瓶颈，并主张物理一致的多模态世界模型可提供必要感知锚点。注意：这是 **position paper**，属观点论证而非实验定论。
5. **书名差异与作者关联披露（`[62]` [datawhalechina/key-book](https://github.com/datawhalechina/key-book)）：**
   - 公众号正文写《机器学习理论导引》；`key-book` 仓库 README 简介同样写《机器学习理论导引》，但其“选用版本”引用行写为《机器学习理论研究导引》（周志华、王魏、高尉、张利军，机械工业出版社，2020-05，ISBN 978-7-111-65424-7，204 页）。
   - 本文作者赵志民本人即为 `key-book` 联合主编之一（详见 [repos/datawhale-key-book.md](../repos/datawhale-key-book.md)），文末推荐属于作者自荐关联项目。
6. **原文细小笔误：** 叠加假设一节出现“又把这双重下降件事扩展到了 Claude 3 Sonnet”（混入前文“双重下降”字样），理解时忽略即可。

## 已核验的 34 条 arXiv 引文清单（题录级核验）

`2104.08894` (Pope et al. 2021) · `2406.01461` (Kiani et al. 2024) · `1708.02691` (Hanin 2017/2019) · `1602.04485` (Telgarsky 2016) · `1512.03965` (Eldan & Shamir 2015/2016) · `1806.07572` (Jacot et al. 2018) · `1811.03804` (Du et al. 2018) · `1902.06720` (Lee et al. 2019) · `1906.08034` (Geiger et al. 2019/2020) · `1609.04836` (Keskar et al. 2016) · `2010.01412` (Foret et al. 2020/2021) · `1703.11008` (Dziugaite & Roy 2017) · `1912.02292` (Nakkiran et al. 2019) · `2201.02177` (Power et al. 2022) · `2301.05217` (Nanda et al. 2023) · `2203.15556` (Hoffmann et al. 2022) · `2305.16264` (Muennighoff et al. 2023) · `1911.01547` (Chollet 2019) · `2206.07682` (Wei et al. 2022) · `2304.15004` (Schaeffer et al. 2023) · `1301.3781` (Mikolov et al. 2013) · `2311.03658` (Park et al. 2023) · `1610.01644` (Alain & Bengio 2016) · `2310.01405` (Zou et al. 2023) · `2405.14860` (Engels et al. 2024) · `2408.10920` (Csordás et al. 2024) · `2405.07987` (Huh et al. 2024) · `2605.28870` (Bangachev et al. 2026) · `2209.10652` (Elhage et al. 2022) · `2506.17673` (Cho et al. 2025) · `1803.03635` (Frankle & Carbin 2018/2019) · `1903.01611` (Frankle et al. 2019/2020) · `1906.02773` (Morcos et al. 2019) · `2002.00585` (Malach et al. 2020)。

（注：文内其余非 arXiv 外链如 NASA、Science、PMLR、AMS、OpenReview、MIT Press、IEEE、Springer、NeurIPS、DeepMind blog、incompleteideas.net、jasonwei.net、transformer-circuits.pub、ICML 与 GitHub 未逐一重抓全文，仅对 `[38]` Sutton 2019、`[34]` Kaplan 2020、`[61]` ICML 2026 Poster 与 `[62]` `key-book` 完成一手核验。）

## 对 wiki 的映射

- [ml-fourteen-hypotheses-map](../../wiki/queries/ml-fourteen-hypotheses-map.md) — 本次升格的 Query 综合图谱
- [bitter-lesson](../../wiki/concepts/bitter-lesson.md) — 对应假设 9
- [paper-scaling-laws-neural-language-models](../../wiki/entities/paper-scaling-laws-neural-language-models.md) — 对应假设 8（Kaplan 2020）
- [embodied-scaling-laws](../../wiki/concepts/embodied-scaling-laws.md) — 幂律假设在具身域的方法论迁移边界
- [paper-prh-jepas](../../wiki/entities/paper-prh-jepas.md) · [paper-platonic-reasoning](../../wiki/entities/paper-platonic-reasoning.md) — 对应假设 12（柏拉图表示假设）
- [paper-linear-representation-vla](../../wiki/entities/paper-linear-representation-vla.md) — 对应假设 11（线性表示假设在 VLA 中的检验）
- [ai-paradigm-evolution-evidence-vs-narrative](../../wiki/comparisons/ai-paradigm-evolution-evidence-vs-narrative.md) — 机制证据与进化叙事审查对照

## 可信度与使用边界

- 本文为微信公众号**二次科普综述**；其 14 项归类是叙事地图，不是学界唯一公认的公理体系。
- 若在研究或工程决策中引用具体论文结论，请回查对应论文原文或站内独立论文实体页。
- 本归档不转载原文受版权保护的正文全文；仅保留结构化提炼、出处链接与一手核验记录。

## 参考来源

- [Datawhale 公众号原文](https://mp.weixin.qq.com/s/CEboFh0OKY5pJPwtcZr-CA)
- [datawhalechina/key-book 仓库归档](../repos/datawhale-key-book.md)
- [Sutton — The Bitter Lesson 归档](sutton_bitter_lesson.md)
- [Kaplan et al. 2020 — Scaling Laws 归档](../papers/kaplan_scaling_laws_arxiv_2001_08361.md)
