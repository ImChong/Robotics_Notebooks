# Simulation tools for model-based robotics: comparison of Bullet, Havok, MuJoCo, ODE and PhysX

> 来源归档（paper / 自由度FreeDof Sim2Real 44 篇参考文献 [20/44]）

- **标题：** Simulation tools for model-based robotics: comparison of Bullet, Havok, MuJoCo, ODE and PhysX
- **类型：** paper
- **出处：** ICRA 2015
- **章节：** 域随机化（[四条路线梳理](https://mp.weixin.qq.com/s/K_6MibGXWwh9OL9eSZxOMg)）
- **入库日期：** 2026-09-20
- **开源状态：** 不适用
- **一句话说明：** 横比主流物理引擎的速度–精度权衡，说明引擎选择本身影响 Sim2Real。
- **沉淀到 wiki：** [`wiki/entities/paper-erez-simulation-tools-comparison-icra-2015.md`](../../wiki/entities/paper-erez-simulation-tools-comparison-icra-2015.md)

## 核心摘录（归纳）

- 支撑文内「gap 出在引擎本身」论点。
- 统一任务下 benchmark 多引擎接触与积分行为差异。

## 对 wiki 的映射

- [paper-erez-simulation-tools-comparison-icra-2015](../../wiki/entities/paper-erez-simulation-tools-comparison-icra-2015.md)
- [freedof-sim2real-44-papers-technology-map](../../wiki/overview/freedof-sim2real-44-papers-technology-map.md)
- [sim2real-four-routes-identifiability](../../wiki/comparisons/sim2real-four-routes-identifiability.md)

## 官方全文核对

- **原文：** [Erez、Tassa 与 Todorov 的华盛顿大学作者存档](https://homes.cs.washington.edu/~todorov/papers/ErezICRA15.pdf#page=1)
- **核对范围：** ICRA 2015 全文的软件框架、一致性度量、四类基准、守恒系统、接触性能、讨论及引擎附录。
- **通读：** 已完成

作者扫描步长，并以细、粗时间步预测的偏差读自洽性，独立记录 CPU 时间。抓取丢失时不能比较完整轨迹；堆叠和多关节链也不共享同一个速度排序。结果只适用于被测引擎版本、模型与参数。
