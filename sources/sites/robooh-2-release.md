# RoboOH 2.0 Release · 开源鸿蒙具身智能版本说明

- **类型：** 官方发布说明与板卡验证资料
- **机构：** 开源鸿蒙具身智能项目管理委员会（OpenHarmony Embodied AI PMC）
- **版本：** RoboOH 2.0 Release
- **官方公告：** <https://gitcode.com/org/openharmony-robot/discussions/5>
- **发布大会时间与承办方（现场报道）：** <https://www.zgjssw.gov.cn/shixianchuanzhen/nanjing/202611/t20261129_8599608.shtml>
- **版本说明 Markdown：** <https://gitcode.com/openharmony-robot/docs/blob/RoboOH-v2.0-Release/release-version/release-notes/RoboOH-v2.0-Release.md>
- **板卡验证报告：** <https://gitcode.com/openharmony-robot/docs/tree/RoboOH-v2.0-Release/release-version/test-report/RoboOH-v2.0-Release>
- **代码：** <https://gitcode.com/openharmony-robot/manifest>
- **核对范围：** 通读发布分支中版本说明全文（版本变化、子系统、源码、编译、四板规格、烧录、镜像、验证报告入口），并核对四份板卡报告的工作表、结果列与例外项；文档分支取样提交为 `1f22afcc2487181604e0edaf2c4160efc4ade5c8`。未对镜像或真机执行独立测试。
- **通读：** 已完成

## 核对摘要

- 版本基线由 OpenHarmony 5.1.0 迁移到 6.1 LTS，发布文档列出 RoboFrame、IBMW、STM32F407 micro-ROS、RoboPi IgH EtherCAT 主站及 Linux 6.6 的实时适配；四个板卡镜像入口随发布说明提供。
- Robo3588 功能表的 76 项记录中，64 项为 `ok`，12 项为「未调通」，集中在扩展板 GMSL2、DI/DO、LAN 和 CAN。不能用板载接口结果替代扩展板验证。
- STM32F407 清单为 39 项，36 项标记「通过」、3 项「部分通过」：UART 时间同步失败分支、UDP 受控不可达恢复的丢包与延迟覆盖、PHY 重协商与地址门控覆盖。部分通过不等于正常路径故障。
- BQ3588HM 功能表 82 项为 `ok`，RoboPi 功能表 65 项标记「通过」。RoboPi 的 ROS 2 表以日志／截图为主，没有统一结果列，不与其他表合算通过率。

## 知识库映射

- [RoboOH 2.0 实体](../../wiki/entities/robooh.md)
- [官方源码核对记录](../repos/robooh-2-source.md)
