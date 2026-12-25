# Fast LeWorldModel（动作前缀并行潜空间规划）

- **类型：** 论文
- **论文：** [arXiv:2606.26217](https://arxiv.org/abs/2606.26217)
- **版本：** v2 · 2026-09-28
- **机构：** 西安交通大学（XJTU）
- **作者：** Yuntian Gao、Xiangyu Xu
- **项目页：** <https://fast-lewm.github.io/>
- **代码：** <https://github.com/Yuntian-Gao/Fast-LeWorldModel>
- **核对日期：** 2026-12-25
- **核对范围：** arXiv v2 PDF 14 页，§1–6、图1–4、表1–5、附录 A–E；项目页、官方仓 README、train.py、eval.py、jepa.py、module.py 关键入口；HF 模型页。
- **通读：** 已完成

## 核心摘录（释义）

1. 共享 ViT 编码当前及未来图像，潜维 192；由当前 latent 投影的状态 token 与动作 token 串联，经 3 层、6 头因果 Transformer 得到各前缀表示。6 层 AdaLN-Zero 残差 MLP 按同一当前 latent 和第 k 个前缀独立预测第 k 步 latent，训练为各预测 MSE 均值加 SIGReg 防表示坍塌。17.9M 参数与 LeWM 18.0M 相当。测试期 CEM 最小化终点 latent 与图像目标 latent 的平方距离；可选一致性项比较一次 25 步预测和先 10 步再 15 步预测，权重 1。
2. 实验与具体条件：见独立实体的实验表。
3. 实验仅仿真，未验证物理机器人闭环。CEM 随 horizon 增长仍需高维连续优化，预测前缀不是任意长程一步预测。代码 README 明确实验 MuJoCo 3.6.0，3.11.0 同结果，但 3.12.0 掉点，复现需固定 simulator/数据版本。

## 对 wiki 的映射

- [独立知识实体](../../wiki/entities/paper-fast-leworldmodel.md)
- [官方仓核查](../repos/fast-leworldmodel.md)
- [项目页核查](../sites/fast-leworldmodel.md)
