# PdfCraft 官方仓库与技术文档

- **原文：** [storytold/pdfcraft](https://github.com/storytold/pdfcraft)。
- **维护者：** ArtCraft Team 与 PdfCraft contributors。
- **固定版本：** [9744bd9](https://github.com/storytold/pdfcraft/tree/9744bd9cede1912687605f296463d94954346440)。
- **核对范围：** 固定版本 README 的功能、架构、命令、限制与授权；架构文档的层级、编辑模型、渲染和前端；CLI 入口、基础命令与批处理实现；对照 automation 工具说明。仅静态核对，未安装或运行。
- **通读：** 已完成

## 核对入口

- [README](https://github.com/storytold/pdfcraft/blob/9744bd9cede1912687605f296463d94954346440/README.md)；[架构说明](https://github.com/storytold/pdfcraft/blob/9744bd9cede1912687605f296463d94954346440/docs/architecture.md)；[Cargo workspace](https://github.com/storytold/pdfcraft/blob/9744bd9cede1912687605f296463d94954346440/Cargo.toml)。
- [CLI 入口](https://github.com/storytold/pdfcraft/blob/9744bd9cede1912687605f296463d94954346440/apps/pdfcraft-cli/src/main.rs)；[info、text 等命令](https://github.com/storytold/pdfcraft/blob/9744bd9cede1912687605f296463d94954346440/apps/pdfcraft-cli/src/commands.rs)；[JSON 脚本分发及报告](https://github.com/storytold/pdfcraft/blob/9744bd9cede1912687605f296463d94954346440/apps/pdfcraft-cli/src/run.rs)；[Automation API](https://github.com/storytold/pdfcraft/blob/9744bd9cede1912687605f296463d94954346440/crates/automation/README.md)。
- 代码可选 MIT 或 Apache-2.0，随附字体、图片和标识另按对应许可证或商标条款处理。
