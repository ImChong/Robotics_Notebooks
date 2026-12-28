# MoMaInf 官方项目主页

- **原文：** https://acondaway.github.io/momainf-homepage/ · [技术报告](https://acondaway.github.io/momainf-homepage/technical-report.pdf)
- **核对日期：** 2026-12-23（北京时间）
- **核对范围：** 完整 HTML 主页更新日期为 2026-12-21，通读中英文系统概览、规范版本、架构、流水线、评测和 CLI 示例。报告全文另见 arXiv v1 归档。预告 Apache-2.0 页脚未证实适用于独立训练代码及数据。
- **通读：** 已完成
- **代码：** 站点称团队仓库维护实现，但页面未给可验证公开实现仓链接。列出 momainf info、robot fetch、bench list、app serve；未核实安装包或执行。
- **对应节点：** [MoMaInf](../../wiki/entities/paper-momainf.md)

默认 600Hz float64 CPU MuJoCo、cuRobo 规划；按任务启用 GPU MuJoCo Warp / Newton implicit MPM。SceneSpec 1.1 封包、AssetSpec 2.1、Robot Bundle 2.0、Data 2.0、Benchmark 0.3；工程描述不视作本地实测。

## 2026-12-28 复核：Preview 页面

实际下载主页（27,928 bytes）、[技术报告摘要](https://acondaway.github.io/momainf-homepage/technical-report.html)（9,975 bytes）、main.js（21,394 bytes）及 [galaxy-data.json](https://acondaway.github.io/momainf-homepage/galaxy-data.json?v=film1)。当前双语页面改为场景预览和报告/引用入口，不再显示历史 CLI 入口。目录 schema_version 1.1，64 条独立 slug/specId，全部 scenespec/1.1，字段含图像、平面轮廓、布局、面积和物体计数。实际运行 JSON 三项断言验证数量/slug 唯一、schema 一致、floor/layout 为列表，通过；没有完整物理模型、材质、任务判据或可运行沙箱包的证据，不将展示目录作为可复现仿真数据集。PyPI momainf JSON 返回 HTTP 404；未核实新的官方实现、模型或数据下载许可证。
