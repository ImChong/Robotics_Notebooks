# Booster Gym: An End-to-End RL Framework for Humanoid Robot Locomotion

> 来源归档（ingest · Robot Learning Paper Notebooks progress 待深读）

- **标题：** Booster Gym: An End-to-End RL Framework for Humanoid Robot Locomotion
- **类型：** paper
- **深读状态：** 待撰写（见 [papers/PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)）
- **计划笔记路径：** `papers/05_Locomotion/booster-gym-an-end-to-end-rl-framework-for-human/booster-gym-an-end-to-end-rl-framework-for-human.md`
- **分类：** 05_Locomotion
- **arXiv：** <https://arxiv.org/abs/2506.15132>
- **入库日期：** 2026-06-11
- **一句话说明：** 列入 Paper Notebooks 阅读进度，深读笔记尚未完成；本文件为 **进度 → wiki** 溯源锚点。
- **核对范围：** 2026-12-07，通读 arXiv:2506.15132 正文 §I–V，含 Fig. 2、Tables I–II 与 Fig. 3–8。
- **通读：** 已完成

## 核心摘录（策展，非全文）

- 本文件锚定 **待深读** 论文在姊妹仓库 `progress.json` 中的条目；笔记完成后应改用笔记页链接并深化 wiki 归纳。
- 知识归纳见 wiki 实体页：[paper-notebook-booster-gym-an-end-to-end-rl-framework-for-human](../../wiki/entities/paper-notebook-booster-gym-an-end-to-end-rl-framework-for-human.md).

## 对 wiki 的映射

- [paper-notebook-booster-gym-an-end-to-end-rl-framework-for-human](../../wiki/entities/paper-notebook-booster-gym-an-end-to-end-rl-framework-for-human.md)
- 分类父节点：[paper-notebook-category-05-locomotion](../../wiki/overview/paper-notebook-category-05-locomotion.md)

## 参考来源（原始）

- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2506.15132>

## 本批核对

PPO Actor/Critic 使用不同的观测信息，策略输出关节目标偏移。论文验证 T1 全向行走、斜坡适应、扰动恢复及 Isaac Gym、MuJoCo 和实机轨迹，测得通信往返 9–12 ms、推理低于 1 ms，并在仿真随机化 0–20 ms 的感知到执行延迟。

- [论文页面](https://arxiv.org/abs/2506.15132v1)
- [论文 PDF](https://arxiv.org/pdf/2506.15132v1)
