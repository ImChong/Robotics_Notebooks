# SimSure 官方验证、修复与发布工具

- **原文：** [sjauhri/simsure 固定提交 cb9df21](https://github.com/sjauhri/simsure/tree/cb9df2197dae7814268476f58e6b1129df3f29d7) · [MuJoCo 测试](https://github.com/sjauhri/simsure/blob/cb9df2197dae7814268476f58e6b1129df3f29d7/docs/TESTS.md) · [Newton 转换及验证](https://github.com/sjauhri/simsure/blob/cb9df2197dae7814268476f58e6b1129df3f29d7/docs/NEWTON.md)。
- **许可：** 代码 MIT；不覆盖资产的逐件许可。
- **核对范围：** README、CLI、MuJoCo 验证与 Newton 验证入口、数据包及依赖；2026-12-04。

`cli.cmd_verify` 在 MuJoCo 路径调用 `gate_mjcf`，后者规整输入，运行静态与动态测试，按 `criteria.judge_object` 汇总并落盘 JSON。verify 命令只验证、不修复。Newton 另设环境，先经 `simsure usd` 从发布资产导出 USD，再由 Newton 原生导入和碰撞路径执行测试；两条路径共用判定规则，但不共用验证器实现。公开仓提供验证、修复、关节先验和数据工具；未确认发布论文单图生成器的可用训练实现或权重。

## 本地验证

用固定提交和 MuJoCo 3.5.0 在 CPU 运行官方手工柜体样例 `simsure verify examples/cabinet_mjcf/cabinet.xml --out …`；约 3.4 秒，返回 0，JSON 为 `Articulated-Standing`、`verified`、无失败门槛；其中 A2/A4 未决、G4/A5 不适用。未运行 Newton、批量修复或训练。
