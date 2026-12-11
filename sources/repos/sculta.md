# Sculta 官方仓库、建模语言与事务求值

- **类型：** 官方仓库与技术文档
- **维护者：** wrong-nebula
- **代码：** https://github.com/wrong-nebula/sculta
- **许可证：** [GPL-3.0-or-later](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/Cargo.toml)
- **源码快照：** `739a894047181249f900253cc953dec98a517fd4`；workspace 版本 0.4.6，不据此推断各分发渠道版本。
- **核对范围：** 固定提交 README、语言与格式参考及架构文档通读；重点静态核对原生 MCP 调用和语言事务求值。未编译、运行或重做评测。
- **通读：** 已完成

## 一手入口

- [固定提交 README 与作者评测](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/README.md)
- [语言、坐标、单位、格式和往返保留矩阵](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/docs/reference/language-and-formats.md)
- [事务与内核架构](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/docs/explanation/architecture.md)
- [原生 MCP 入口与工具派发](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/crates/sculta-mcp/src/main.rs) · [语言求值入口](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/crates/sculta-lang/src/lib.rs)

## 核对摘记

- MCP 的四种工具是 eval、inspect、tx 和 export。eval 的附带导出在场景求值成功后调用；导出错误被附到响应，不等同于求值错误触发的回滚。
- STEP 对适用的几何可恢复解析面的边界表示，其他网格可能退化为平面面片。GLB 能交换网格和部分材质参数，不保留所有输入场景属性。
- README 区分 67 组跨实验室配对、另一套 12 项任务试验以及本地构建与导出时间；不能混用分母或把建模计时视作含模型请求的系统端到端时延。
- [对应详情节点](../../wiki/entities/sculta.md)
