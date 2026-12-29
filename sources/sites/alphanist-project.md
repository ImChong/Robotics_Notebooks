# AlphaNIST 项目页

> 来源归档（site / 项目页）

- **类型：** 论文项目页
- **链接：** <https://alpha-nist.github.io/>
- **论文：** <https://arxiv.org/abs/2610.13354>
- **核查日期：** 2026-10-12
- **一句话说明：** AlphaNIST 项目页：以 AlphaGo/AlphaZero 类比讲二元奖励装配，含 NIST 任务板、经验多样性、成功引导采样、20 任务单策略实验与涌现行为视频。

## 核查结论

- 栏目：装配挑战、机器人可以有创造性、如何学习（Experience diversity、Success-guided sampling）、单组件装配实验、涌现装配行为；视频与图为本页资产。
- 页面没有 GitHub 链接，也没有 “coming soon” 提示；仅外链 AlphaGo/AlphaZero 介绍、NIST 任务板页面和 SGS 项目页（sgs-rl.github.io，是另一项目页而非代码）。
- 结论：截至 2026-10-12 **代码未发布**（论文称评审修订期后发布），不建 repos 归档。

## 2026-12-29 复查

论文仍为 v1；项目页仍主要展示仿真结果。官方 Isaac Lab 3.1.0 已实际包含 [NIST contrib 训练源码](https://github.com/isaac-sim/IsaacLab/tree/ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278/source/isaaclab_tasks/isaaclab_tasks/contrib/nist)，源码明确引用 AlphaNIST，详见 [源码归档](../repos/alphanist-isaaclab-v31.md)。[Web Demos](https://isaac-sim.github.io/IsaacLab-Web-Demos/?demo=alphanist) 返回 HTTP 200，页面说明 Newton WASM 和本地浏览器推理；未运行浏览器策略或验证 demo 资产。旧日期的开放结论仅代表 2026-10-12。

## 对 wiki 的映射

- [`wiki/entities/paper-alphanist.md`](../../wiki/entities/paper-alphanist.md)
