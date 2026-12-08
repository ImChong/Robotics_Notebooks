# Ruckig 一手资料

> 来源归档（repo / 官方文档）

- **标题：** Ruckig
- **类型：** repo
- **链接：** <https://github.com/pantor/ruckig>
- **入库日期：** 2026-11-03
- **线索来源：** [wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md](../blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md)
- **许可（核查）：** MIT（LICENSE：MIT，Lars Berscheid 2021；README 徽章 MIT）
- **最近提交：** 2026-09-29
- **论文 / 文档：** Berscheid & Kröger，Jerk-limited Real-time Trajectory Generation with Arbitrary Target States（RSS XVII 2021，arXiv:2105.04830，README 与 arXiv 均已核对）
- **沉淀到 wiki：** [`wiki/entities/ruckig.md`](../../wiki/entities/ruckig.md)
- **核对范围：** 2026-12-07，官方 README 的周期接口、输入输出、waypoints、离线计算、跟踪、稳定性与构建。
- **通读：** 已完成

## 一手描述（README / 官方文档）

README：Ruckig 对「state-to-state」运动保证时间最优；允许给中间位置做路点跟随，此时联合计算路径及其时间参数化。

## 本批核对

实时示例在每次 update 后以 pass_to_input 传递状态。不同接口功能和部署形式按上游版本区分。

- [pantor/ruckig，提交 4b30fdc9](https://github.com/pantor/ruckig/tree/4b30fdc917360740092b6a07baa263876d9ba15d)
- [README.md](https://github.com/pantor/ruckig/blob/4b30fdc917360740092b6a07baa263876d9ba15d/README.md)
