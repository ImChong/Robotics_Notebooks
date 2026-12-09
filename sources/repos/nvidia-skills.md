# NVIDIA Skills 官方资料

- **类型：** 官方仓库 / Agent Skills 目录
- **仓库：** <https://github.com/NVIDIA/skills>
- **核对版本：** [40af08d](https://github.com/NVIDIA/skills/tree/40af08d)，按用户提供快照
- **官方文档：** <https://docs.nvidia.com/skills>
- **在线目录：** <https://build.nvidia.com/skills>
- **机构：** 英伟达（NVIDIA）
- **代码与技能：** 公开；仓库说明代码采用 Apache-2.0，文档与 skills 采用 CC BY 4.0，具体文件以其许可声明为准。
- **入库日期：** 2026-11-05

- **核对范围：** 核对 NVIDIA/skills 固定提交 506c8241 的 README 安装、验证与目录，以及 omniverse-cad-to-simready 的 SKILL.md

## 核对范围

- **通读：** 已完成

已读快照 README、skills/README.md、`omniverse-cad-to-simready/SKILL.md` 与其 `BENCHMARK.md`，以及官方 Skills 首页。目录其他技能、其依赖参考文档和可执行脚本尚未逐项通读，不能据此声称核验整个技能库。

- 快照目录由产品仓库镜像，`npx skills add nvidia/skills --list` 用于列出可安装项。
- [CAD to SimReady 技能](https://github.com/NVIDIA/skills/blob/40af08d/skills/omniverse-cad-to-simready/SKILL.md)是文档驱动的分阶段编排；材料与物理属性赋值走 Content Agents，步骤及前置条件见原文。
- [评测报告](https://github.com/NVIDIA/skills/blob/40af08d/skills/omniverse-cad-to-simready/BENCHMARK.md)列 8 项任务、每项 1 次尝试；Claude Code overall 54% → 91%，Codex 对应数据不可用。是该任务集的报告结果，不应外推到一般场景。

## 对 wiki 的映射

- [NVIDIA Skills](../../wiki/entities/nvidia-skills.md)

## NVIDIA Skills（英伟达智能体技能库） 的一手资料复核

- 单技能与产品插件是两套发布形式。CAD 技能给出环境前置、USD 处理路径和交付边界，实际转换依赖 Omniverse 的工具与环境。
- 对应条目：[NVIDIA Skills（英伟达智能体技能库）](../../wiki/entities/nvidia-skills.md)
