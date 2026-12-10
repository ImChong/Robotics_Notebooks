# Modo: Hybrid Neuro-Physical Simulator and Fidelity Benchmark v0.1

- **类型：** repo
- **作者或维护者：** Priyanshu Yadav
- **机构：** 独立维护项目
- **核对范围：** 作者仓库 README、Fidelity v0.1 实验说明及 benchmarks/fidelity.py 的真值、缓存、想象和度量入口
- **通读：** 已完成
- **官方仓：** https://github.com/CLICKPCLICK/modo-sim
- **固定源码入口：** [benchmarks/fidelity.py](https://github.com/CLICKPCLICK/modo-sim/blob/842a10c72ac3ab751254cddcdb057e890ef1ffaa/benchmarks/fidelity.py)
- **附属资源：** https://huggingface.co/datasets/clickpclick/modo-pusht
- **附属资源：** https://doi.org/10.5281/zenodo.24980993

## 核心摘录

1. v0.1 统一输入动作协议，闭环时每个环境的状态仍会让同一策略给出不同动作；另用 MuJoCo 真值动作序列做开环预测，不能把两条闭环轨迹说成完全相同动作。策略集由 10 个训练检查点加随机与保持参考组成，按目标区覆盖打分并计算秩相关。 对 wiki 的映射：[详情](../../wiki/entities/modo-sim.md#核心原理)。
2. 官方 v0.1 CPU 世界模型各 3 个动力学训练种子，20 个 rollout 种子的表中 Spearman 0.87 ±0.01 和 0.88 ±0.02；对照物理 oracle 0.94，冻结世界 −0.38。README 旧 v0 另有 0.92，不与修正后的 v0.1 混用。 对 wiki 的映射：[详情](../../wiki/entities/modo-sim.md#评测)。
3. 即使 oracle 有真实物理，闭环接口仍从连续位姿估算速度，接触使微小差异放大。增加专家数据主要降低覆盖偏差与开环误差，不足以证明排名改善。项目当前只覆盖平面的 Push-T；3DGS 是路线图，不等于已复现实景渲染。 对 wiki 的映射：[详情](../../wiki/entities/modo-sim.md#对比与消融)。
