# OpenFOAM Claude Suite（swtbkim/openfoam-claude-suite）：固定原文核对

- **固定原文：** <https://github.com/swtbkim/openfoam-claude-suite/blob/3863d6d917c2e70f0f433264b8a853fbe9635ea1/README.md>（swtbkim 3863d6d 固定 README）
- **核对范围：** 完整上游 README；与原有静态时序归档核对职责
- **通读：** 已完成

README 明确 of-post 可监视正在运行的案例，of-doctor 以故障签名做诊断；of-sim 将模拟流程分段设置验证闸门。

区分 OpenFOAM 日志状态、收敛检查和工程验收，另用网格敏感性与独立参考验证。

验证闸门仅为工具支持，不能证明任意边界条件、网格和物理模型都正确。
