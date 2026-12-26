# smoothing_the_score · 官方源码

- **类型：** 代码仓库
- **机构：** 威斯康星大学麦迪逊分校（University of Wisconsin–Madison）
- **论文：** https://arxiv.org/abs/2601.19285v3
- **代码：** https://github.com/XinyuZhou2001/smoothing_the_score
- **固定版本：** [93850d939459d9e8941fefb85ffa3758a65467ce](https://github.com/XinyuZhou2001/smoothing_the_score/tree/93850d939459d9e8941fefb85ffa3758a65467ce)，2026-06-30 Update README.md，MIT
- **开放状态：** main 26 个版本管理文件，未见标签、GitHub Releases（页面明确无 release）、模型 checkpoint、依赖清单或 Code/models；README 仅说明稍后发布使用说明。论文摘要称代码与模型公开，当前未在该官方仓找到权重。
- **核对范围：** 2026-12-26 获取固定 commit，阅读 README/LICENSE、Code/main.py、run_lib.py train 核心及 eval 结构、losses.py 完整核心实现、VE 配置、sampling.py 的 PC/ODE 入口与实现；19 个 Python 文件 AST 解析通过。没有运行 GPU 训练，缺失模型目录无法完整实例化。有数学示例独立核算，不是模型复现。
- **通读：** 已完成

## 核查的实际代码与论文差异

- main.py 的 flags 指定 config/workdir/mode，run_lib.train 先导入 models.ddpm/ncsnv2/ncsnpp 与 models.ema（快照不存在），随后按 dataset 获取迭代器、预载最多 98 batches 作为近邻池，训练/评估 step 由 losses.get_step_fn 分派。
- VE CIFAR10/CelebA 配置 continuous=False、conditional=False、PC reverse_diffusion + langevin、num_scales 1000；模型结构本身缺失，不能检查是否确实去除 embedding。CIFAR 配置 n_iters=500001、EMA .999；论文 1M、.9999；CelebA 配置 batch128、论文64。
- get_smld_loss_fn 固定 ResNet-18 特征、L2 归一化并分块余弦距离取 KNN，失败降级 pixel cdist；预先计算训练特征。默认硬编码 k=1、temperature_factor=0；sigmas 正，因此 low_noise_mask 永不触发，当前源码默认未运行 temperature 分支。
- compute_explicit_score 使用 T=√d（论文实验主设置 σ_collapse/σ）、log 权重 −d/(2T) log(dist²/d+epsilon)，各分量除当前样本的 scheduled sigma²，而非逐中心最优 σ_j*²。是不同的代理计算；不能声称一比一复刻 Eq.10/11。
- sampling.py PC 每步 corrector→predictor，返回 sde.N×(n_steps+1)，配置 1000 scales、1 corrector step 对应 2000 调用计数，与论文表标 1K NFE 口径不完全相同。ODE solve_ivp 用预设连续时间；未见论文真实最近点噪声 σ_n* 的 ODE 实现于该入口。
- 最小数学核查（独立标量）：同温度 softmax logit 差 6 时，T=1/10/100 的最大权重分别约 .99753/.64566/.51500，证明该示例的权重软化，不证明图像泛化或代码完整性。

## 对 Wiki 的映射

- [Score Smoothing 论文详情](../../wiki/entities/paper-score-smoothing-diffusion-generalization.md)
