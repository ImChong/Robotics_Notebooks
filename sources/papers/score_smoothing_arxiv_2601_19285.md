# Smoothing the Score Function to Enhance Generalization in Diffusion Models

- **类型：** 论文
- **论文：** https://arxiv.org/abs/2601.19285
- **原文版本：** [v3 HTML](https://arxiv.org/html/2601.19285v3) · [v3 PDF](https://arxiv.org/pdf/2601.19285v3)（61 页；2026-01-27 首发、2026-09-10 v3）
- **作者：** Xinyu Zhou、Jiawei Zhang、Stephen J. Wright
- **机构：** 威斯康星大学麦迪逊分校（University of Wisconsin–Madison）
- **代码：** https://github.com/XinyuZhou2001/smoothing_the_score · [源码核对](../repos/smoothing-the-score.md)
- **核对范围：** 2026-12-26 取得 v3 PDF，按同版 HTML 通读摘要、§1–7、参考文献、Preface、Literature Review、Notation Table、附录 A.1–A.7、B.1–B.6、C，核对可提取公式、实验表格与图注。未独立重训或逐张检查大量生成图像与记忆配对图；图像内容以作者报告为依据。
- **通读：** 已完成

## 核心发现

- 有限经验数据是离散分布，加入高斯噪声后得到混合分布。其 score 是各高斯分量梯度的后验加权和，低噪声下权重陡峭；在邻近中心间，小扰动可能使后续采样分别走向不同训练样本。
- Noise Unconditioning 移除模型的显式噪声尺度输入，而不是从前向加噪和损失中移除噪声。在噪声尺度按 log-uniform 抽样、损失按 σ² 加权时，模型学习跨中心、跨噪声尺度的统一混合 score，梯度流目标固定。附录 A.6 给出 DSM 与 ESM 相差参数无关常数的推导。
- Temperature Smoothing 在低噪声条件下改变近邻中心 score 权重，使用各自最优尺度与温度软化；这是学习平滑代理而非严格原统一混合分布。实验的 ResNet-18 512 维特征做 KNN，目标仍在像素空间。过大的温度或邻域会损害图像质量。
- 附录 A.5 谱分析依赖固定最优壳近似、共同温度及近邻条件；B.2.4 的 200 CIFAR-10 中心、1000 重叠点、η=0.001，平均局部线性扩张率 27.7656（T=1）降至 0.9853（T≥10⁵），并非全局连续性保证。
- Noise unconditioning 的 ODE 若直接使用固定日程而实际噪声更小，更新可能超调；SDE 的期望平方残差反馈解释有自校正趋势，但不是逐轨迹稳定性保证。最近训练点估计真实噪声会增加检索成本。

## 关键评测与条件

| 条件 | 指标 | 作者报告 |
|---|---|---|
| Cat-Caracal 1200 张训练图；每法 1000 张生成；像素近邻 r=d1/d2<2/3 | 标记记忆数 | Conditioning 128；Unconditioning 92；T=1/σ,K=30 11；K=100 4；T=7/σ,K=10 4 |
| CIFAR-10 每法 100k 生成，像素 top50 相对距离 1% 尾部、InceptionV3 特征阈值 β=2、人工筛选 | 记忆对（去除 3 类重复车图） | 324 / 264 / 238 / 172（Conditioning / Unconditioning / T=1/σ K10 / K30）；全量 514（正文）或 512（Fig25 图注）/447/530/426，K10 不是全量改善 |
| CIFAR-10 SDE (PC), 表1标称 1K NFE | train/test FID | 6.49/6.56 (conditioning)、7.33/7.34 (unconditioning)；T=7/σ,K100 pixel 50.81/51.08，feature 7.96/7.98 |
| CelebA 64² SDE (PC), 表1标称 1K NFE | train/test FID | 7.25/7.81 → 7.07/7.34；T=10/σ K100 pixel 61.97/60.91，feature 8.40/8.19 |
| 两张 L40S，前 1000 batch，CIFAR-10（128 batch） | 秒/batch、峰值 GB | conditioning 0.3551/16.22；feature KNN T=5/σ K30 0.3540/16.86 |
| CelebA 64²（64 batch），同测试协议 | 秒/batch | 0.4115（baseline）、0.5066（pixel KNN）、0.4168（feature KNN） |
| ImageNet 64²、CelebA-HQ 256² | 定性生成图 | 作者展示，没有量化 FID |

FID 的测试集/训练集比值只是粗略泛化代理；像素近邻比例在 CIFAR-10 上未能分离模型。重复训练图仍会记忆，建议去重。源码快照无法直接兑现论文全部实验；详见仓库核对。没有机器人动作策略或真机数据，不能把图像结果外推为操作成功率。

## 对 Wiki 的映射

- [Score Smoothing 论文详情](../../wiki/entities/paper-score-smoothing-diffusion-generalization.md)
