# DIVE-Mapping 官方项目仓库与实现状态

- **仓库：** https://github.com/zxyzhong/DIVE-Mapping
- **固定版本：** [070bdb299137ed062769be8e0156e52bc2009d8cf5b9b4f7230078fd0ce11afb](https://github.com/zxyzhong/DIVE-Mapping/tree/070bdb299137ed062769be8e0156e52bc2009d8cf5b9b4f7230078fd0ce11afb)（git ls-remote 返回）。
- **作者入口：** [共同一作 Lijie Wang 主页](https://norwegiansmokedsalmon.github.io/) 将此仓作为 Project 并标为 LEMON-Mapping++ / T-RO 2027 Underreview；预印本 [2612.41852v1](https://arxiv.org/abs/2612.41852v1) 声明将开源。
- **核查日期：** 2027-01-01。
- **核对范围：** GitHub REST 公开仓元数据与顶层文件列表、固定版本原始 README 全文、作者主页对应项目条目；仓库只有 505 B README（论文引用 BibTeX），无代码、配置、可运行脚本、公开模型权重或 LICENSE，GitHub license 字段为空。截至核查未找到匹配版本的独立官方源码、补充视频与自采数据链接。
- **通读：** 已完成（指现有 README，不代表不存在的实现已发布/审读）。

公开论文提供公式和系统架构，可核对数值及自行实现验证。当前不能运行作者的 C++/ROS/GTSAM 完整管线；RAP/FAST-LIO2/HBA 等上游方法不能冒充 DIVE-Mapping 实现。未把论文中的 C++/ROS 环境当作当前仓可运行证据。不开源许可时不推定可商用。有新 release 后应重新核对固定源码、构建/运行及数据。

- **映射：** [DIVE-Mapping](../../wiki/entities/paper-dive-mapping.md)
