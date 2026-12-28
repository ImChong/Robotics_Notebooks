# ForceWorld: A Force World Simulator with Visual and Force Feedback

> 来源归档（paper / arXiv 全文核对）

- **标题：** ForceWorld: A Force World Simulator with Visual and Force Feedback
- **类型：** paper
- **作者：** Yefei Chen, Yaxuan Li, Zhongyi Zhou, Junjie Wen, Jinming Li, Minjie Zhu, Yaxin Peng, Chaomin Shen, Yichen Zhu
- **arXiv：** [2612.30334](https://arxiv.org/abs/2612.30334)（v1，2026-12-18；项目页标注 `Accepted by ICLR 2027`）
- **原文链接：** https://arxiv.org/html/2612.30334
- **项目页：** https://forceworldsimulator.github.io/
- **代码状态：** 截至 2026-12-28 项目页与论文未列 GitHub 代码链接
- **机构：** 现行机器人（Current Robotics）、华东师范大学（East China Normal University）、上海大学（Shanghai University）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 正文（第 1–5 节：Abstract、Introduction、Related Work、无力传感器 NEXT 电机电流外力矩估计、Wan DiT 联合视频–力流匹配去噪、TARE/AMP/PACE 三项机制、弹力带标定验证、四任务对比 TACO/Ctrl-World、Push-T 穿透测试、三类力感知策略闭环评测与 Conclusion）并核查项目页。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **无传感器力监督**：复现 NEXT 在无接触轨迹训练 LSTM 估计自由空间力矩，再从操作时电机电流换算力矩减去自由空间估计，得双臂 12 维外力矩代理 $\widehat{\boldsymbol{\tau}}^{\mathrm{ext}}$；弹力带拉伸实验平均 Spearman $\rho=0.97$。
2. **联合视频–力去噪与三机制**：在 Wan 视频 DiT 内拼接视频 token 与每帧 1 个力 token（复用时间 RoPE，空间旋转为单位阵），共享自注意力与 FFN；① **TARE**：零初始化残差时序 Transformer 增强帧级力嵌入；② **AMP**：独立零初始化力–动作调制头直接调制力 token（带调制 dropout）；③ **PACE**：对高负载阶段加大力损失权重。初始力矩作为干净锚点每步复位。
3. **主要指标**：四项真机双臂任务（擦白板、开锁、削黄瓜、拧灯泡）较 TACO 高负载力矩 RMSE 降 **26.6%**（0.364→0.267），接触 AUROC 0.592→0.846，PSNR 14.33→17.16 / LPIPS 0.453→0.341；Push-T 视觉穿模率由纯视觉的 **65%** 降至 **5%**；评测三类力感知策略（ForceVLA、$\pi_{0.5}+\tau_{\mathrm{ext}}$、FAWAM）共 12 个组合（每组合真机/虚拟各 20 次），Pearson $r=\mathbf{0.956}$、任务平均 MMRV **0.0125**（$\pi_{0.5}+\tau_{\mathrm{ext}}$ 跨 checkpoint $r=0.941$）。

## 对 wiki 的映射

- [ForceWorld 论文实体页](../../wiki/entities/paper-forceworld.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
