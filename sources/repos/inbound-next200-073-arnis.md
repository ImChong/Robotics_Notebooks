# Arnis｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/louis-e/arnis/blob/d7a1915619c334dce8c66eeb560275c9a93e5578/README.md>
- **核对范围：** 固定 README 的使用方式、地理数据引用、命令行定位、主许可证及 Luanti 映射例外。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

README 说明 GUI 选择地理范围后生成世界，而 CLI 用 bbox 限定批处理；主仓 Apache-2.0，但 Luanti 的 src/luanti_block_map.rs 映射来自 MC2MT，为 LGPL-2.1 或更高版本。

## 工程应用与适用边界

将地理框范围、上游数据源和输出格式锁定后再比较同一地区的生成差异，分开核查数据许可。

输出是游戏体素，不是机器人刚体/接触物理模型；上游地图也非实时现场测量。
