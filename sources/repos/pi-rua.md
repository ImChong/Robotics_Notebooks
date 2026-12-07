# Pi-RUA 官方文档与源码

- **类型：** 机器人操作与导航评测框架
- **维护方：** 香港大学 SAIL（仓库组织 hku-sail）；项目致谢原始 Uni-Robot-Agent 架构及集成贡献者。
- **源码：** [官方仓库](https://github.com/hku-sail/Pi-RUA) · [固定提交 5451494](https://github.com/hku-sail/Pi-RUA/tree/5451494fc743dc9722a880befea92e2409947899)（2026-12-05，北京时间）
- **官方文档：** [在线文档](https://hku-sail.github.io/Pi-RUA/) · [配置与框架](https://github.com/hku-sail/Pi-RUA/blob/5451494fc743dc9722a880befea92e2409947899/docs/guides/one-config-one-harness.md) · [评测设置](https://github.com/hku-sail/Pi-RUA/blob/5451494fc743dc9722a880befea92e2409947899/docs/guides/evaluation-setting.md) · [复现指南](https://github.com/hku-sail/Pi-RUA/blob/5451494fc743dc9722a880befea92e2409947899/docs/guides/reproducibility.md)
- **许可：** 自有框架 MIT，[许可原文](https://github.com/hku-sail/Pi-RUA/blob/5451494fc743dc9722a880befea92e2409947899/LICENSE)保留 Uni-Robot-Agent 贡献者版权；模型、仿真器、场景和数据须遵各自许可。
- **核对范围：** 固定提交 README、统一配置、评测协议和复现文档；比对 exp_runner 冻结流程、episode 入口、会话及工具执行；不把上游 Uni-Robot-Agent 论文视为 Pi-RUA 自身论文。
- **通读：** 已完成

19 项上游 CPU 单元测试通过，覆盖类型、规范化及 harness 配置和冻结逻辑。未调用模型接口、启动仿真或连接真机。

- 对应实体：[Pi-RUA](../../wiki/entities/pi-rua.md)。
