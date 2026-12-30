# Learning Beyond Gradients｜启发式学习的原始构想

- **类型：** 作者个人技术博客（非同行评审论文）
- **作者：** Jiayi Weng（翁家翌）
- **发布：** 2026 年 5 月（作者 BibTeX）
- **原文：** <https://trinkle23897.github.io/learning-beyond-gradients/>
- **源码与实验材料：** <https://github.com/Trinkle23897/learning-beyond-gradients>（固定 [7cff1ca](https://github.com/Trinkle23897/learning-beyond-gradients/tree/7cff1ca13f6e41c63ac283e3c4ba5c10cb850b15)）
- **核验日期：** 2026-12-30
- **核对范围：** 中文原文从异常现象至 HL/HS 定义、持续学习、复杂度、局限、免责声明、致谢与引用；附录 A.1 全部实验说明及 A.2 复现入口；核对固定仓库 README、heuristic_learning/README、requirements 与完整路径清单。未逐帧观看媒体、运行仿真或复跑所有案例。
- **通读：** 已完成

## 核心摘录（归纳）

- HL 将经验反馈用于改变可执行的软件结构，而不是仅优化神经权重。作者区分更新过程 HL 与其维护对象 HS；后者包含策略、状态表示、实验台账、测试/回放和记忆。
- 作者以回归测试、固定种子复盘和版本记录保护旧行为，同时认为规则耦合、测试漏洞和缺少重构仍会导致遗忘或过拟合。适用于可重复反馈任务，不保证通用感知、长期规划或稳定性。
- 早期作者报告：Breakout RAM 三次达到 864 分，图像版本的 14,504 步是已构建策略后的迁移预算，不是从零总预算；Ant 默认 MPC 5 回合平均 6005.521；HalfCheetah 五回合平均 11836.693。Atari57 共 342 条开发轨迹，约 9.7M 环境步时 native_obs/ram 中位 HNS 为 0.81/0.59；比较未折算智能体推理开销，不能宣称总成本优于 PPO。
- 公开仓库包含相关 Atari/MuJoCo 实验脚本、CSV 与记录；另有五个小型 Gymnasium 基准的显式开发、留出、审计拆分，标量搜索只允许开发集。未发现根许可证，不能把可访问等同于可商用。
- 原文是后续 Beating Neural Nets with Code 的前置思想来源。作者设想将大模型的更新逻辑与快速执行层分离，但没有在该博客展示用户随后转述的无人机竞速实验。两者不得混为同一成果。

## 对 wiki 的映射

- [Beating Neural Nets with Code](../../wiki/entities/beating-neural-nets-with-code.md)
- [Coding Agent 验证闭环](../../wiki/methods/coding-agent-verification-loops.md)
- [无人机竞速演示待核线索](../notes/heuristic-learning-drone-racing-pending.md)
