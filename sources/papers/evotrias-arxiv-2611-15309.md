# Where Autonomy Belongs: A Separation of Powers for Agentic Program Evolution

> 来源归档（paper）

- **arXiv：** [2611.15309v2](https://arxiv.org/abs/2611.15309v2) · [正文 HTML](https://arxiv.org/html/2611.15309v2) · [PDF](https://arxiv.org/pdf/2611.15309v2)
- **作者：** Zhengyang Ai, Tong Liu, Jingxian Tang, Xiaobing Du, Tao Xiao, Fengshi Zhang, Zishuo Li, Xiaodong Ai, Pinyan Lu
- **机构：** 华为 Taylor Lab、上海财经大学（论文首页署名）。
- **版本：** v1 于 2026-11-11 提交，v2 于 2026-11-21 修订。
- **项目页：** <https://evotrias.github.io/>
- **代码：** <https://github.com/openJiuwen-ai/FAST-Evolve>
- **核查日期：** 2026-12-13。
- **核对范围：** v2 正文 §1–7；附录复核 A.6–A.7、A.10、B.1–B.2、C.8、C.10–C.11。
- **通读：** 已完成
- **对 wiki 的映射：** [EvoTrias](../../wiki/entities/paper-evotrias.md)

## 正文核对要点

- §4：轮次调度、候选构造与适应度判定由分开的角色负责，彼此通过明确的数据接口交换信息。
- §6.1：相对未修改的 OR-Tools CP-SAT，本地搜索实验在全部 300 个实例和 60 实例子集的增益分别为 13.2% 和 16.9%，后者是子集口径。
- §6.2 Figure 6：GLM-5.2、七个 Math 任务、完整 50 轮的平均 token 计价成本为 41.37 美元，CORAL-4 为 115.10 美元，约低 64%；三种控制器主导基线成本更低。
- Appendix A.10 / B.1：结果随底座变化；主结果默认采用受保护评测，内部适应度可能是公开指标的归一化或反向变换。
