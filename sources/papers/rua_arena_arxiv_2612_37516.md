# RUA-Arena: Benchmarking Recursive Self-Improvement for Robot-Use Agents

- **论文：** <https://arxiv.org/abs/2612.37516>
- **HTML 全文：** <https://arxiv.org/html/2612.37516v1>
- **PDF：** <https://arxiv.org/pdf/2612.37516v1>
- **版本：** v1，2026-12-22；CC BY-NC-SA 4.0
- **作者：** Xingwu Zhang、Jingyi Zhang、Yuxi Wei、Fan Feng、Duanyang Du、Changxu Wei、Zhiyu Zheng、Dongzhou Cheng、Xiaojuan Qi、Jiangning Zhang、Jiaxing Huang
- **机构：** 香港理工大学、南洋理工大学、香港大学、香港中文大学、阿伯丁大学、上海创智学院、浙江大学
- **项目页：** <https://xwzhang221.github.io/RUA-Arena/>
- **代码：** <https://github.com/xwzhang221/RUA-Arena>
- **资产：** <https://huggingface.co/datasets/XingwuZhang/RUA-Arena-Assets>
- **核对范围：** 2026-12-24 通读 arXiv v1 HTML §1–6、Impact Statement、参考文献、附录 A–D、图1–6说明、表1–2及 A.1/B.1/C.1–6/D.1。另读官方项目页、GitHub README/安装/协议/运行/安全/自定义适配器文档、实际关键代码与汇总 JSON，CPU 入口实测另见源码归档。
- **通读：** 已完成

## 原文脉络与条件

- §3、附录 A/B：539 oracle 核验布局，30任务族（单臂15、双臂15），8场景和四本体。81 Dev、458 OOD，主榜210个 canonical（每族7）；额外51 Dev、278 OOD 留出。Practice K=6，成功两种子提前停止；S08/D07 仅一 Dev，练习/Dev 验证共用。冻结后每场景一次；主榜 G-Instr 仅直接改写，更难 I2/I3 留在附加池。
- §4、附录B：七 harness 是 Zero-Shot、RPent、ENPIRE、ASPIRE、EmbodiedEvo、RoboRSI、SEEK；三基座 Gemini4 Neon、GPT-6.3 Astra、GPT-6-Luna，matched medium/关闭快速解码；前相机640×480、腕相机 RGB/标定/proprioception。五个 harness 还可用从 RGB 派生感知；全过程计入墙钟。35 EEF 步上限、Astra720秒、Neon1080秒。
- §5、附录C：最佳 OOD Astra 68.9%、Neon48.3%、Luna2.2%；Astra EmbodiedEvo 与 RPent 1.7pp 差 p=.739。作者以30个任务族为簇进行10,000次配对 bootstrap。单臂／双臂差异混有任务域组成，不能只归因为协调能力。C.2 全210回合 RPent vs EmbodiedEvo AT-SR(600)47.7 vs43.1；表2 OOD180口径46.5 vs42.3。
- C.3：Astra/Neon 1,271 个终态谓词通过，其中96个路径物理无效，剩1,175 个通过连续监控。Luna早于连续监控阶段，13个通过事后审计未推翻。
- §5.4、附录D：六任务族 panel 42回合/条件，其中36 OOD；EE K=0 44.4%、K=6 61.1%，解冻77.8%，三次重试80.6%，其中时间效率并无等比例提升；统计区间宽。论文指出只具备模拟桌面、两个跨本体对，移动、实机、变形体和跨任务长期学习仍待验证。

## 对 wiki 的映射

- [RUA-Arena 独立节点](../../wiki/entities/paper-rua-arena.md)
- [项目页](../sites/rua-arena-official.md)
- [代码与资产](../repos/rua-arena.md)
