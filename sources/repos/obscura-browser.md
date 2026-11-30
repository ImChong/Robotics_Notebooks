# Obscura · Apache-2.0 浏览器源码

- **类型：** 官方开源代码与文档
- **仓库：** <https://github.com/h4ckf0r0day/obscura>
- **官网：** <https://www.obscura.sh/>
- **文档：** <https://docs.obscura.sh/>
- **取样版本：** `5ebbec7b25d6ec52fb3f2114b37d4ac6b061d876`，主分支取样，非发行标签。
- **核对范围：** 通读官方架构、Playwright/CDP 接入、部署与各 crate 的分工描述，并静态核对 Rust 工作区、导航派发、页面和渲染层、仓库许可；未编译或运行浏览器。
- **通读：** 已完成

本地开源 Rust 实现和官网托管方案是两个交付范围。公开仓库含 CLI、CDP、页面生命周期、DOM、V8 绑定、网络、原生渲染、MCP 和库入口。CDP 兼容性以实际支持的接口及页面行为为准；公开 README 的性能数字是维护者的测试结果，官网也有不同的服务指标，不能合并成通用结论。本归档侧重获准网页的读、渲染与自动化测试。

- [Obscura 知识节点](../../wiki/entities/obscura-browser.md)
