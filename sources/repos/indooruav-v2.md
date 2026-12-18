# IndoorUAV-v2 官方 UE5 示例

- **源码：** https://github.com/valyentinee/IndoorUAV-v2
- **固定提交：** [ceab275](https://github.com/valyentinee/IndoorUAV-v2/tree/ceab275f656d42092801ece4178705ab793370b1)
- **核对范围：** 根 README、`ue5/environment` 配置/测试，`ue5/trajectory/fly.py` 和 `capture.py`，`ue5/evaluation/online.py`、`policy.py` 及其 README。源码静态核对两种运行模式；标准库单测 13/13 通过（包括模拟 UE 回调及本机 HTTP），无实际 UE5 或真机复现。
- **发布边界：** 有 UE5 示例实现，未见配套场景包、论文训练权重、NavMaster 完整实现或评分流水线；固定提交未发现根许可证文件，不将 ModelScope 许可字段外推到代码。
