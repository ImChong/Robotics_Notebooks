# QMimic: Simple and Fast Humanoid Motion Tracking with Model-Free Off-Policy Reinforcement Learning
- **类型：** paper
- **论文：** https://arxiv.org/abs/2612.49114v1 · https://arxiv.org/html/2612.49114v1
- **作者：** Thomas Bi, Carmelo Sferrazza, Raffaello D’Andrea
- **机构：** 苏黎世联邦理工学院（ETH Zurich）、Amazon FAR
- **日期：** 2026-12-30 提交，12-31 arXiv 公告。
- **项目：** https://thomasbi.me/qmimic/
- **代码：** https://github.com/thomasbi1/qmimic
- **核对范围：** v1 HTML 全文摘要、§1–4、图1–3图注、表1、参考文献1–26及附录A–C的表2–3与判据；未独立重跑训练。
- **通读：** 已完成

## 方法摘录（归纳）

以同一129,514条 BONES-SEED 动作训练 G1，仿真转移进 replay，目标熵和折扣率组合3×3（九组共享actor/critic，抽样时随机重标记），部署低熵组 gamma=0.99 的平均actor。32,768并行环境（基础 HE-FastSAC 4,096），33,554,432条回放（主机内存紧凑 float16）；actor 首层2048、critic3072，均4层，8个critic更新/迭代、8192 batch，policy delay2。训练隐藏层矩阵使用Muon，输出层AdamW，bfloat16、RMSNorm、镜像对称、最近64步占采样四分之一；critic额外读取0.5/1/2/4s参考和剩余时间。策略梯度来自critic，不对仿真或学习动力学求导。

每2,500迭代全库物理自测约23s。近期失败分配额外0.1×2^(-t/250)起点/迭代，余下机会一半轮转覆盖，一半按损失回报比例与最大归一化误差乘积平方抽样；非轮转起点半数从头、半数在失败或最大误差前2s内。镜像共用风险，超30s动作分为重叠片段。训练终止限为评价失败限的80%。评价根高度误差>25cm或竖直上轴分量差>0.8即失败。

## 实验与时间定义

表1：相同129,514动作、方法各自仿真评测/机器人建模。QMimic 10min 全部10个种子各自至少一次零失败、15min回报0.958；MimicNow 15min/0.954，SuperMimic 2×H100 9.8h（19.6 GPU小时）/0.896（15min），XMimic H100 58s/0.966（1min）。启动计时含缓存编译、训练内自测；额外500迭代曲线测量时间不计。非持久零失败：之后偶有失败。均匀采样消融30min约140条失败；不放大网络与环境30min约50条失败，且迭代率快3×但回报较低（各5种子）。
独立 MuJoCo Warp 全动作不裁片评测（表3）：5,500迭代9.8min，7/10种子零失败、最差3、0.948；7,500迭代12.6min，10/10、0、0.953；10,000迭代16.5min，8/10、1、0.956；50,000迭代78.5min，9/10、2、0.964。跨模拟器回报约低0.003。均为作者报告，未做真机迁移；不能由自测零失败推出未见动作或真实稳定性。

- [官网归档](../sites/qmimic-project.md)
- [代码归档](../repos/qmimic.md)
- [wiki](../../wiki/entities/paper-qmimic.md)
