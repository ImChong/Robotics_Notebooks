# 3DCodeVerse: Exploring 3D Worlds as Code

> 来源归档（ingest）

- **论文：** <https://arxiv.org/abs/2610.22341>
- **项目：** <https://3dcodeverse.com/>；[项目页归档](../sites/3dcodeverse.md)
- **代码：** <https://github.com/gaoypeng/3dcodeverse>；[仓库归档](../repos/3dcodeverse.md)
- **日期：** 2026-10-15；**入库：** 2026-10-29
- **机构：** 南加州大学、耶鲁大学、罗切斯特大学、加州大学圣迭戈分校、哥伦比亚大学、南洋理工大学、加州大学圣克鲁兹分校、Google DeepMind、Philo Labs。

## 摘要

- 可执行 3D 程序数据集结合公开数据、转换与智能体生成数据；验证记录随样本保存。
- Harness 使用多智能体规划、执行检查、空间测量和视觉评估反复修复生成程序。
- 论文报告固定任务上微调提升程序执行率；特定人工成对比较中报告 90% 胜率，不能泛化为所有模型或任务。

## 对 wiki 的映射

- [3DCodeVerse 实体](../../wiki/entities/paper-3dcodeverse.md)：机制、结果、开放边界。

## 版本化原文复核

- **原文：** <https://arxiv.org/pdf/2610.22341v1>
- **核对范围：** §3–6、表 1–4 和附录 C 的运行与失败计分。
- **通读：** 已完成

固定方言的运行版本、测试集及随机种子。表 2 的 212 题综合测试中，9B 从 0 到 84.9%，27B 从 51.9 到 92.9%；前者只 SFT，后者 SFT+DPO，不能直接把两者增幅解释成规模消融。

运行通过只表示产生结果（GLSL 为成功编译），对目标的 mesh F@0.05 与渲染相似度另外计分；失败项在两项保真度上记零。
