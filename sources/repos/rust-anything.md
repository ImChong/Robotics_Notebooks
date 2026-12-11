# Rust Anything 官方仓库与差分迁移文档

- **类型：** 官方仓库与技术文档
- **维护者：** Erkam Yaman（GitHub：erkamyaman）
- **项目：** https://rustanything.ai/
- **代码：** https://github.com/erkamyaman/rust-anything
- **许可证：** [MIT](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/LICENSE-MIT)
- **源码快照：** `f30047fe935e2aabc672bab1b582740322364b7c`，该提交的 [Cargo.toml](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/Cargo.toml) 声明 5.3.1，不把主分支快照等同于发布标签。
- **核对范围：** README 全文；真实案例、语言验证状态及隐私说明的相关段落；CLI 单元迁移、录制与门禁调用链。未整仓审计或执行。
- **通读：** 已完成

## 一手入口

- [固定版 README](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/README.md) · [真实项目记录](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/docs/real-world.md) · [验证状态](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/docs/STATUS.md) · [隐私说明](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/docs/privacy.md)
- [CLI 入口](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/src/main.rs#L2711) · [go 编排](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/src/go.rs#L381) · [验证入口](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/src/go.rs#L818) · [gate 实现](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/src/gate.rs#L2771)

## 核对摘记

- `go` 选取热点后创建或复用绑定。无可用录制时，TS/JS 与 Python 路径尝试采集实际调用，其他路径用生成的输入；录制可复用时会校验其来源。未给 agent 时不会自行生成 Rust。
- `check` 先编译再做差分，一般失败与已接受差异均不会让 `go` 自动切换，随后才调用 `gate`。启用还取决于语言和绑定支持。独立门禁可包括格式、Clippy、测试及占位实现等检查；历史案例不能默认通过后来新增的门禁。
- Prettier 测试的 17,224 个匹配样本包含 1,363 个落回旧实现的样本；官方状态列出约 7.9% 回退。速度数字只适用于作者所列负载。
- CLI 不等于模型提供方。按官方隐私说明，本工具不收集遥测，但外部 agent、包管理器与依赖审计不服从同一数据边界。录制会运行原实现；脱敏输出与原始录制是不同产物。

## 对 wiki 的映射

- [Rust Anything 独立工具详情](../../wiki/entities/rust-anything.md)
