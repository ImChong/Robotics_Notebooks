# Nex-N3-266B-Base：官方模型规格与发布状态 | Official Model Specifications

- **发布方：** 上海创智学院（Shanghai Innovation Institute）。
- **官方仓库：** https://github.com/sii-nex/Nex-N3-266B-Base
- **原文：** [官方 README 固定版本](https://github.com/sii-nex/Nex-N3-266B-Base/blob/aaed82379b459a36d231b8713e6a0ab601221b83/README.md)。
- **核对范围：** 2026-12-02 通读该版本完整 README，覆盖模型规格表及 Release 部分；核对仓库文件清单和 [GitHub Releases](https://github.com/sii-nex/Nex-N3-266B-Base/releases)。未运行模型。
- **通读：** 已完成
- **资料范围：** README 与配图已公开；模型、Tiny-SFT 数据集和技术报告标注待发布。该版本未见模型配置、权重、代码、性能表格或许可证文件。
- **知识页：** [Nex-N3-266B-Base](../../wiki/entities/nex-n3-266b-base.md)。

## 原文要点

官方公布的是 BF16 基座的架构规格：总参数 265.4B、每 token 活跃 13.8B，43 层中前 3 层使用稠密前馈，后 40 层使用混合专家。每个 MoE 层有 256 个路由专家和 1 个共享专家，路由部分每 token 选择 6 个。注意力另有独立配置：2 层滑窗后交替配置 CSA/HCA，注意力索引器为 top-512。最大上下文标注为 1,048,576 token。路由规则和长上下文效果需等实现与评测验证。
