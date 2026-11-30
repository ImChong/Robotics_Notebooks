# RoboOH 2.0 · 发布清单、RoboFrame 与 IBMW

- **类型：** 官方源码
- **发布说明：** <https://gitcode.com/org/openharmony-robot/discussions/5>
- **Manifest：** <https://gitcode.com/openharmony-robot/manifest>
- **RoboFrame：** <https://gitcode.com/openharmony-robot/RoboFrame>
- **IBMW：** <https://gitcode.com/openharmony-robot/IBMW>
- **核对范围：** 读取 2.0 发布清单 `default.xml`、`chipsets/all.xml`、`robot/robot.xml` 中的系统基线、板卡与机器人组件引用；读 RoboFrame 的系统架构、部署入口、机器人技能文档与 Program Gateway 源码关键路径，核对 IBMW 的构建、传输、执行器说明。未递归下载整套系统，也未编译或烧录。
- **通读：** 已完成

| 组件 | 取样提交（2026-11-30） | 核对点 |
|---|---|---|
| manifest | `8473d42e8b5955f9c620b080da5398f67a49f039` | 发布分支 `RoboOH-v2.0-Release` 与标签 `RoboOH-v2.0.0-Release` 当时指向同一提交；OpenHarmony 基线为 `OpenHarmony-v6.1-LTS` |
| RoboFrame | `88961c578744f2a38bd5b773a9a92837b6a1a9a8` | Agent 启动、部署配置、技能网关授权和取消，与独立策略推理入口的区别 |
| IBMW | `189305d8545eb2ff9e94d784c084a27fa3174f58` | 独立构建的中间件，按配置加载传输后端与调度执行器 |
| kernel_linux_patches | `8a2dbd9` | OpenHarmony 6.1 LTS 发布分支含 Linux 6.6 补丁目录 |

发布清单对 RoboFrame、IBMW 等组件使用发布**分支**引用。固定 manifest 标签不等于固定所有子仓的快照，复现实验还应记下各子仓提交。源码仓默认分支的新增能力不据此算作 2.0 的能力。

## 知识库映射

- [RoboOH 2.0 实体](../../wiki/entities/robooh.md)
- [官方版本说明与报告归档](../sites/robooh-2-release.md)
