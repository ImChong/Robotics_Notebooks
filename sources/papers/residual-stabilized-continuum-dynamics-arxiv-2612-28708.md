# 腱驱平面连续体的残差稳定动力学 / Real-Time Residual-Stabilized Cartesian Backbone Dynamics for Planar Tendon-Driven Continuum Robots

- **原文：** [arXiv:2612.28708v1](https://arxiv.org/html/2612.28708v1)。
- **作者：** Ke Wu、Fangju Yang、Xiaohui Zhang、Junda He 等。
- **核对范围：** §I–VI：变分、力驱与位移驱动、积分残差、运行耗时、硬件比较；HTML 未列独立附录。
- **通读：** 已完成
- **未获得的独立材料或局限：** 只针对平面骨架；实物实验是给定输入的形状预测，不是空间连续体或闭环任务空间控制验证。

## 技术与实验核对

变分建立两条耦合动力学方程，经 Galerkin–Tau 空间离散；对残差规定衰减并解析微分，显式积分每更新只需求解一次线性系统；支持腱力及腱位移输入。

50 µs 仿真步长下四个用例残差有界，显式欧拉三个出现快速增长；平均 0.0984 ms／次约为 GVS 耗时的 1/12。四个硬件位移输入试验，快速阶跃峰值 4.9%，其余低于 2.4%。
