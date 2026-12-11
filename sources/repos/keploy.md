# Keploy 官方仓库与流量录制回放文档

- **类型：** 官方仓库与技术文档
- **机构：** Keploy
- **项目：** https://keploy.io/
- **代码：** https://github.com/keploy/keploy
- **许可证：** [Apache-2.0（仓库 LICENSE）](https://github.com/keploy/keploy/blob/64755fdb7a770fc61d0743a84fdd8a63637b83b9/LICENSE)
- **源码快照：** `64755fdb7a770fc61d0743a84fdd8a63637b83b9`；不是断言该提交对应文档提到的 3.9.31 发布版。2026-12-11 查询 GitHub API，仓库有 20,187 星，仅为查阅快照。
- **核对范围：** 官方 README、架构与 CLI 文档中的录制、回放、文件和云端传输说明；源码中 CLI 入口、入站与出站录制、HTTP 回放及报告分支。非整仓审阅，未运行。
- **通读：** 已完成

## 一手入口

- [固定版本 README](https://github.com/keploy/keploy/blob/64755fdb7a770fc61d0743a84fdd8a63637b83b9/README.md)
- [官方架构、录制回放步骤与数据去向](https://keploy.io/docs/keploy-explained/how-keploy-works/)
- [官方 CLI 命令参考](https://keploy.io/docs/running-keploy/cli-commands/) · [安装与账号说明](https://keploy.io/docs/concepts/installation/)
- [record 入口](https://github.com/keploy/keploy/blob/64755fdb7a770fc61d0743a84fdd8a63637b83b9/cli/record.go) · [test 入口](https://github.com/keploy/keploy/blob/64755fdb7a770fc61d0743a84fdd8a63637b83b9/cli/test.go)
- [录制服务](https://github.com/keploy/keploy/blob/64755fdb7a770fc61d0743a84fdd8a63637b83b9/pkg/service/record/record.go) · [回放和 HTTP 比对](https://github.com/keploy/keploy/blob/64755fdb7a770fc61d0743a84fdd8a63637b83b9/pkg/service/replay/replay.go)

## 核对摘记

- `record` 通过服务工厂获取 Recorder 并调用 `Start`，收集双向流；入站用例经 `InsertTestCase` 保存，出站 mock 独立持久化。官方文档列出的常见产物是 `keploy/test-set-N/tests/*.yaml`、本组 `mocks.yaml` 和报告。
- `test` 调用 Replayer 的 `Start` 和 `RunTestSet`；常见 HTTP 分支通过 `simulate` 重送请求，`compareHTTPRespForReplay` 对比结果，`InsertTestCaseResult` 写入报告。
- 录制时依赖真实参与；回放时代理为匹配的调用提供录制响应。支持的协议、噪声配置、回放模式和数据去向要按所用版本确认。
- **对 wiki 的映射：** [Keploy 独立工具节点](../../wiki/entities/keploy.md)
