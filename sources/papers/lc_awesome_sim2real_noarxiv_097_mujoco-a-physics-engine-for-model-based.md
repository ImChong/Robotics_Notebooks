# MuJoCo: A physics engine for model-based control

> 来源归档（LongchaoDa AwesomeSim2Real 策展索引级）

- **列表：** [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real)
- **分组：** Robotics Environments
- **编号：** 097/139
- **入库日期：** 2026-09-18
- **arXiv：** （无 / 非 arXiv）
- **出处：** IEEE/RSJ International Conference on Intelligent Robots and Systems
- **论文：** <https://ieeexplore.ieee.org/document/6386109>
- **代码：** <https://github.com/google-deepmind/mujoco>（现行公开实现，Apache-2.0；2012 论文尚未开源）
- **作者原文：** <https://roboti.us/lab/papers/TodorovIROS12.pdf>（UW 旧路径已重定向至作者档案）
- **DOI：** 10.1109/IROS.2012.6386109
- **作者：** Emanuel Todorov、Tom Erez、Yuval Tassa（University of Washington）
- **通读：** 已完成
- **核对范围：** 2026-12-25 作者 IROS 2012 PDF 8 页 §I–V、Fig.1–3、Table1–3、式(1)–(6) 与参考文献；现行官方 main 的 sample/basic.cc（blob ff310e9fc1468299dbb9df4e1c1be6d75c15f86c），未运行仿真。
- **Highlights（清单）：** LongchaoDa AwesomeSim2Real 收录；分组 Robotics Environments。 本页为策展索引级节点，细节以原文为准。
- **沉淀到 wiki：** [`wiki/entities/mujoco.md`](../../wiki/entities/mujoco.md)

---

## 论文原始结果
- 2012 采用广义关节坐标、CRB/RNE、稀疏分解与速度步进；等式约束投影、接触冲量解后积分。四元数位置维数与速度维数可不同。原文给隐式互补、凸优化、对角近似三类接触算法，当前实现须另核对官方 Computation。
- Table 1 无约束 29-DoF humanoid 单线程 MuJoCo 123,000 evalu/s，SD/FAST 130,000；Table 2–3 为 18-DoF humanoid 30 步周期轨迹的逆动力学/有限差分，6接触点在24线程（两颗6核 X5860、超线程）390,000 evaluations/s，单线程42,000。非真机频率、非GPU训练吞吐；作者当时未系统验证接触物理准确度。
- 原文计划免费向非营利研究开放，现行源码则为 Apache-2.0；历史与现行许可不同。

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/mujoco.md`](../../wiki/entities/mujoco.md)
- 列表实体：[`wiki/entities/awesome-sim2real.md`](../../wiki/entities/awesome-sim2real.md)
