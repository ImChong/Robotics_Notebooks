# DeepHand：MIDAS Hand 中文社区复刻

- **社区项目仓库：** https://github.com/open-embodied/deephand
- **上游项目：** https://midas-hand.com/
- **版本：** `4bff9070d674900737e5ecba82f541216ddec9e8`（2026-11-25）
- **核对范围：** 根 README 的原型归属、BOM、装配、校准、许可；板卡目录与控制 API、MuJoCo、重定向和遥操作 README；静态检查 CLI 和子目录许可，未上电运行。
- **通读：** 已完成

DeepHand 是 Open Embodied 将 UCLA RoMeLa MIDAS 公开设计复刻并补充中文说明后的社区版本。根 README 报告 16 总自由度、13 主动自由度、283 个三轴触觉单元，无独立同协议硬件对比。上游 MIT 许可按各子目录文件和上游署名核对，不能仅凭 README 推断所有外部资料许可。此归档并入既有 MIDAS 节点，避免把同一设计误归为两个硬件方案。

## 许可分层

在上述固定提交中，社区仓根目录没有 LICENSE；控制 API、MuJoCo、重定向和遥操作四个软件子目录分别保留 MIT 许可，不能据此推断通信板或整仓许可。[MIDAS 上游授权页](https://midas-hand.com/citation.html) 将 CAD、STEP、3MF、URDF、BOM 和装配设计列为 CERN-OHL-P-2.0；网站文案等一般文档为 CC BY 4.0。使用具体文件时以它所在目录和声明为准。
