# SOES（OpenEtherCATsociety/SOES）

> 来源归档

- **标题：** SOES — Simple Open Source EtherCAT Slave
- **类型：** repo / EtherCAT 从站协议栈
- **仓库：** <https://github.com/OpenEtherCATsociety/SOES>
- **核查版本：** `28459b2`（`README.md`、`LICENSE`、`CMakeLists.txt`、`soes/` 与 `applications/` 目录）
- **许可证：** GNU GPL v2（`LICENSE` 含模板与宏例化特殊例外声明）
- **通读：** 已完成
- **知识节点：** [SOES (Simple Open EtherCAT Slave)](../../wiki/entities/soes.md)

## 原文要点

- SOES（Simple OpenSource EtherCAT Slave Stack）是由 OpenEtherCATsociety 维护的轻量 C 语言开源 EtherCAT 从站协议栈，与主站 SOEM 同组织维护。
- 仓库顶层包含 `soes/`（核心从站栈）、`drivers/`（硬件适配层）、`applications/`（如 `linux_lan9252demo`、`rtl_slavedemo` 等示例）以及 `CMakeLists.txt`。
- 核心实现涵盖 `ecat_slv.c` 初始化与周期轮询、CoE/FoE/EoE 邮箱处理、PDO 打包解包（`RXPDO_update`/`TXPDO_update`）及应用回调钩子。
