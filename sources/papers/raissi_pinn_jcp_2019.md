# Raissi et al. (2019) · Physics-informed neural networks

- **类型：** 原始期刊论文，Journal of Computational Physics 378: 686–707，2019-02-01。
- **作者：** Maziar Raissi、Paris Perdikaris、George Em Karniadakis。
- **机构：** 布朗大学、宾夕法尼亚大学。
- **原文：** [DOI: 10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045) · [正式版 PDF（爱荷华州立大学教师网页托管）](https://faculty.sites.iastate.edu/hliu/files/inline-files/PINN_RPK_2019_1.pdf)。
- **早期预印本：** [Part I：正问题](https://arxiv.org/abs/1711.10561) · [Part II：反问题](https://arxiv.org/abs/1711.10566)。同一团队后在期刊版合并展示；不是一个拥有同一 arXiv ID 的版本链。
- **项目：** [作者讲解](../sites/raissi-pinn.md) · [配套源码核对](../repos/raissi-pinn.md)。
- **核对范围：** 期刊正文 §1–5、附录 A–C；对照 2017 年两篇预印本、作者讲解及连续时间 Burgers 示例源文件。
- **通读：** 已完成

## 原文要点

1. §2–3：连续时间模型对解网络关于时空坐标做自动微分，在有限采样点惩罚 PDE 残差；离散时间模型将隐式 Runge–Kutta 阶段嵌入多输出网络。
   - **对 wiki 的映射：** [连续与离散模型](../../wiki/entities/paper-raissi-pinn-2019.md#核心原理)。
2. §4：在给定算子族下，反问题联合拟合解和未知系数。主文例子包括绕圆柱 Navier–Stokes 和 KdV；不自动发现任意方程结构。
   - **对 wiki 的映射：** [正反问题对照](../../wiki/entities/paper-raissi-pinn-2019.md#实验与对比)。
3. 附录 A、B 以 Burgers 方程分别检验正问题和参数识别；§5 明确经典数值方法并非应该被 PINN 取代。
   - **对 wiki 的映射：** [工程实践与局限](../../wiki/entities/paper-raissi-pinn-2019.md#局限与风险)。
