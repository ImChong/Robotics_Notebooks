# FreeCAD Automation Skill（Cai-aa）

- **原仓库：** [Cai-aa/freecad-automation-skill](https://github.com/Cai-aa/freecad-automation-skill)，2026-12-22 复查返回 404。
- **版本：** 作者 Cai-aa，提交 [ca12e96fa07e61082809b5ed3c6565cf2d98e6f3](https://github.com/qwer2479/freecad-automation-skill/commit/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3)。第三方仓库保留了原提交，与历史核对记录的 `ca12e96` 一致。未确认作者迁移到此仓库。
- **核对范围：** 2026-12-22 通读 [SKILL.md](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/SKILL.md)、[零件建模](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/references/part-modeling.md)、[文件导出](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/references/export.md) 和 [文档管理](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/scripts/fc_connect.py)。追踪 [建模](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/scripts/fc_part.py) 的 Body、基准面、草图、矩形约束与 Pad，以及 [导出](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/scripts/fc_export.py) 的形状提取、STEP 和 STL 路径。
- **通读：** 已完成
- **开放情况：** 此提交可读取源码与参考文档，根目录没有 README 或许可证。无法据此确认再分发授权。未安装或执行该副本。
- **发现线索：** [CAE / CFD 技能清单](../blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)只提供项目名与功能描述。
- **知识节点：** [FreeCAD Automation Skill](../../wiki/entities/cai-aa-freecad-automation-skill.md)

## 从建模到文件交付

技能说明要求本地 FreeCAD 0.21+，支持宏、命令行脚本和嵌入式 Python。调用者需自行准备脚本并导入辅助模块。形状导出与文档保存是两个调用。前者从对象取 Shape，后者将可继续编辑的文档保存为 FCStd。

文档还列出装配、工程图与高级工作台。这次只核对参数化零件与导出主线，未对这些可选路径做运行验证。
