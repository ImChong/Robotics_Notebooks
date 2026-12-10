# PySOEM（bnjmnp/pysoem）

> 来源归档

- **标题：** PySOEM
- **类型：** repo / EtherCAT Python 绑定
- **仓库：** <https://github.com/bnjmnp/pysoem>
- **PyPI：** `pysoem` 1.1.14（Author: Benjamin Partzsch；文档：<https://pysoem.readthedocs.io>）
- **许可证：** MIT（`LICENSE`）；底层封装的 SOEM 为 GPLv2+ link exception
- **核查版本：** HEAD `README.rst`、`LICENSE` 及 PyPI 元数据 JSON
- **通读：** 已完成
- **知识节点：** [pysoem](../../wiki/entities/pysoem.md)

## 原文要点

- PySOEM 是针对 [Simple Open EtherCAT Master Library (SOEM)](https://github.com/OpenEtherCATsociety/SOEM) 的 Cython 封装，用于在 Python 中对 EtherCAT 从站设备开展基础系统测试与调试。
- README 列出的核心功能包括：输入/输出过程数据（PDO）读写、SDO 读写、EEPROM 读写以及 FoE 读写；EoE 列在 Todo 中。
- 明确提示实时应用需特殊考量；在 Linux 下运行 PySOEM 脚本需管理员（root）权限，在 Windows 下需 Npcap（WinPcap API-compatible Mode）或 WinPcap。
