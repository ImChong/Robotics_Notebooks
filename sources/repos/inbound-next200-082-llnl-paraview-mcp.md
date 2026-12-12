# ParaView MCP（llnl/paraview_mcp）｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/llnl/paraview_mcp/blob/30242a0a6768eaf4192529bb78096cfee3292c73/README.md>
- **核对范围：** LLNL 固定 README 的运行链、客户端兼容性声明与 BSD-3 许可。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

当前 main/dev 连接依赖 pvserver 与 ParaView 客户端同步，README 明示新版本已经弃用这一同步特性，客户端视口可能不显示服务器侧内容。

## 工程应用与适用边界

接入时用同样的已知小数据分别验证命令执行、服务器管线状态与客户端视口，不用单张截图判断前两项。

这是研究代码，不证明支持任意版本或能替代独立数值求解与后处理检验。
