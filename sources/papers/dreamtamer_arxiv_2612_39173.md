# DreamTamer: From Lucky Samples to Reliable Futures in Action Conditioned World Models

- **类型：** paper
- **原文：** https://arxiv.org/abs/2612.39173
- **全文：** https://arxiv.org/html/2612.39173v2
- **版本：** v2，2026-12-24（v1 提交 12-23）
- **机构：** 上海交通大学、蚂蚁集团、南京大学、华南理工大学、华中科技大学、浙江大学
- **作者：** Haobo Li、Yanhong Zeng、Zeyu Lou、ZePeng Lin、Haoran Qian、Qin Zhao、Zhihao Xie、Yujun Shen、Zhipeng Zhang
- **项目：** https://robbyant-research.github.io/DreamTamer-projpage/
- **代码：** https://github.com/robbyant-research/DreamTamer
- **权重：** https://huggingface.co/Robbyant-Research/DreamTamer
- **核对范围：** v2 HTML 全文 §§1–5、附录 A.1–A.6、B、图注及 Table1–14 全部正文和公式；未逐帧观看完整 supplementary video 或实际训练。
- **通读：** 已完成
- **入库日期：** 2026-12-26
- **映射：** [DreamTamer](../../wiki/entities/paper-dreamtamer.md)

## 机制
固定 history、action 和 initial noise，先执行确定性 prefix；在采样 step k 注入一次不同噪声，之后确定性 denoise 完成每分支，比较 terminal reward；只对这个 transition 做 GRPO 更新。早期对交互结果的影响大，晚期大多影响画面外观；不是改推理架构或减少步数。
- sensitivity S(k)=各条件分支终局 reward 标准差的均值；固定基座校准，q∝S(k)。附录严格最优分配为 RMS 条件标准差 T_k，只有 spread相似时与均值吻合，且仅针对均值 reward estimator 的独立分层分配，不是一般梯度方差最优证明。
- gradient 原乘 delta_t/noise，权重 $(\nu_k/\bar\nu)(\Delta t_{max}/\Delta t_k)$ 消去 scheduler 标量因子；剩余 Jacobian、advantage、噪声仍不同。
- downside A=γ[d−λ min(d,0)^2]，d=reward−group mean，λ=50；不是按 group std 标准化。负尾额外加罚，高于均值不额外惩罚。
- Rsim=SSIM+PSNR/32−LPIPS，运动 FDCE 比较前景轨迹相对 anchor 的位移，训练共同可见支持；评估固定16 anchor、GT 可见帧对丢失/大误差 cap100px，分辨率影响不能跨骨干比较。Ctrl-World 实际只 similarity，Genie 与 DreamDojo joint reward。
- LoRA rank/alpha64，32 H20、16 branches/condition；Genie/DreamDojo/Ctrl-World denoise15/35/50，lr8e-5/4e-5/5e-5；short/long 29/104、13/49、57帧；CtrlWorld14 autoregressive interactions CFG1，预算1800 step 对应4×64分支更新/step，发布配置7200更新。训练选择最高 validation reward，非实机性能。

## 结果
- Genie AgiBotWorld 1000 short /750 long，head PSNR25.28→26.78 short、22.40→23.92 long；FDCE3.23→2.23、6.74→5.09。DreamDojo PSNR21.68→23.19/19.39→21.08；FDCE11.16→8.35/18.66→15.55。各4样本，worst-of-four 由 visual reward 最小取同一 sample（FDCE 单独最大），不是所有未来或置信度保证。
- DROID 256窗口，外部/腕相机，Ctrl-World/PersistWorld/Ours external PSNR23.59/24.09/24.70，LPIPS variance vs Ctrl-World 减86.01%；DROID motion error 仅232/256有效 anchor windows per view，tracking failures 单独列。
- RoboArena 128条真实执行（32 success,96 failure），只在记录的动作下生成4个未来（每模型512），Qwen3.8 judge。success recall 72.7/81.3/90.6%，agreement76.4/80.7/83.2%，judgeability79.3/84.8/89.1%，worst balanced accuracy68.2/77.6/79.2%，all four correct68.8/75.0/78.9%。不是真机 policy success，也不代表 judge 对物理状态有精确测量；always failure baseline 75% accuracy。实际 denominator 按论文指标定义，不从圆整百分数臆造混淆矩阵。
- reward hacking Fig7 similarity-only 1.391 > joint1.376 却 FDCE63.1 vs15.0；平均消融 9.20→8.38px，PSNR23.32→23.25，完整任务互有权衡。DreamDojo 400 steps 去 scaling/sensitivity PSNR −.50/−.59dB, 去 downside −.14dB；comparison 800 vs1000 steps，皆 similarity-only。
- Appendix A.6 DiffusionNFT 相同 H20/LoRA/35 steps/16 conditions×16 sample，用34 re-noise、Flow-GRPO/DreamTamer 单transition；joint reward最终0.8151/1.0434/1.0869；NFT峰1.0808 step240，Ours 峰1.0888；不同实验不能混算 GPU hours。
- 局限：部分可观察条件可能本来有多种真未来；降随机方差不能校准真实不确定性。基座很少正确时 RL 不能凭空补物理能力，依赖标签准确与动作对时，非真实3D动力学或力学验证。
