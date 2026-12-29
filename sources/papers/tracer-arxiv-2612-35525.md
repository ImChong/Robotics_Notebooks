# TRACER: Temporal Response-Aware Calibration for Error Reduction in Quantized Causal World Models

- **原文：** [arXiv:2612.35525v2](https://arxiv.org/abs/2612.35525v2) · [PDF](https://arxiv.org/pdf/2612.35525v2)，2026-12-25。
- **作者：** Yufeng Yuan、Shuaiting Li（共同一作）、Jiahao Wang、Jingye Chen、Qiuyu Wang、Hao Ouyang、Yujun Shen、Haibin Shen、Yao Yao。
- **机构：** 南京大学、浙江大学、蚂蚁集团。
- **核对范围：** v2 27页，§1–5、参考文献、附录A–K、Algorithm1、表1–13、图1–11图题；另核对固定源码、项目及权重清单。
- **通读：** 已完成

## 核读要点

- 保留BF16历史KV存储，量化的是投影计算；固定query下value敏感度为历史注意权重平方和，key另乘query通道平方、head温度平方及value-output残差范数平方。RoPE相邻通道平均；局部对角Gauss–Newton替代忽略跨token/通道耦合、query变化和后续步传播。
- 16条校准轨迹由BF16候选隐藏描述子k-center挑选；拟合数据来自量化模型自己生成轨迹。先用ridge求同一输入下全精度与冻结量化投影输出残差，再按输入Gram Cholesky和通道度量加权SVD压至rank32，α32，ρ=.25，ridge倍率.001；尺度先平方根均值归一化、clip .25–4、平方再归一化后混合uniform。两轮重新生成量化轨迹，每轮完全替换修正，不累计增量；SVDQuant替换自身同rank分支。
- HY-World和LingBot1.3B表1八配置 W3A8平均Image+2.43、尾3秒+3.22；W4A8 +.81/+1.12；LingBot1.3B/GPTQ W3A8最大+5.39。W4A6平均+.90。导航/物理合理性是生成视频代理指标，而非真实机器人验证。
- 5秒16fps RTX5880 Ada 48GiB，5预热5计时中位数、不含模型加载和MP4；同CPU T5的4卡14B BF16 32.42s/43.09GiB→GPTQ+TRACER 26.89s/17.68GiB（17.05%/58.98%下降）；GPU T5异步22.47s/28.27GiB rank0（30.7%下降但不同时得到17.68GiB最大值）。单卡14B BF16 OOM，量化+修正69.20s、41.56GiB PyTorch allocated。相对GPTQ最高2.95%延迟、.05GiB峰值额外开销。
- 2卡异步VAE减整clip延迟但GPU秒/帧增加；HY-World首chunk 2.15→2.10s变化小。4卡CP4数值归约顺序不同会有轨迹漂移。图1中1.44倍加速与3.65倍模型常驻内存节约属于不同指标。
- 两轮8张H20轨迹/单H20拟合，1.3B 8min、14B56min、HY30min、Matrix12min；ρ及轮数根据WBench选择，非独立跨数据集调优验证。闭式最优仅指固定采样和度量下秩约束目标。

[知识页](../../wiki/entities/paper-tracer.md)
