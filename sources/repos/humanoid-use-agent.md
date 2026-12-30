# Humanoid-Use Agent (HUA)

- **类型：** repo
- **项目：** https://qiuqiucave.github.io/Humanoid-Use-Agent/
- **代码：** https://github.com/QiuQiuCave/Humanoid-Use-Agent
- **固定提交：** [8116eba872e18b7aa2ff940318a597fc42226f45](https://github.com/QiuQiuCave/Humanoid-Use-Agent/tree/8116eba872e18b7aa2ff940318a597fc42226f45)，v0.4.0
- **作者：** Ziyu Qiu、Xintao Yan 等，香港大学（项目署名）。
- **核对范围：** 2026-12-30；项目页完整可见文本、README、Anchor/SONIC、协议及 G1 相关指南、许可证 NOTICE；重点核读 HUA-5P 的入口、协议、五点插值、bridge、body/controller、episode/verify、plant、测试与 kitchen.json，HUA-Motion 的公共 agent/action 接口。未对所有其它后端及 GUI 逐行审计、未下载视频或权重，也未运行整个物理回放。
- **通读：** 已完成
- **许可：** 原创软件与 Stable-1000 导出 Apache-2.0；Unitree 描述 BSD-3-Clause；Anchor 1 模型权重与特定元数据 CC BY-NC 4.0；SONIC 独立下载按上游许可。

## 核对入口

- [Anchor 1 文档](https://github.com/QiuQiuCave/Humanoid-Use-Agent/blob/8116eba872e18b7aa2ff940318a597fc42226f45/docs/anchor.md)：默认 HUA-Motion；可用 HUA-5P 切换 Anchor/SONIC。安装器固定 upstream Anchor 源码 6d8f0db5fec4d8196706e3183ef208bf4c934307、模型 b63cbc26d96be4726896afafa8b116852252eca0、ORT 1.16.3，校验哈希与关节顺序；离线 CPU 目标通过 JSONL 传递 5 帧×5点稀疏参考和本体观测，返回29关节目标与64D token。
- [SONIC 文档](https://github.com/QiuQiuCave/Humanoid-Use-Agent/blob/8116eba872e18b7aa2ff940318a597fc42226f45/docs/sonic.md)：同一14条已录制 HUA-5P 决策可以换后端重新物理执行，但 Linux 参考运行抓取后搬运1.42 m掉落，目标架检查失败。不能用录制的 finish 代替验证。
- [项目主页](https://qiuqiucave.github.io/Humanoid-Use-Agent/)：跨本体 G1/R2、FetchMan 341/450（75.8%）为作者仿真报告；精选24段成功视频不等于24/24随机测试；All 单轮、Bowls 三轮。HUA-Bench 标注 Coming Soon。
- 核验：在 CPU 内存环境解析9个相关 Python 源文件（不含替代的空 package 壳）；提取原仓 DecisionsTest 的两项协议测试执行通过。用原测试初始参考和原 kitchen.json 回放13条五点指令的 reference-only 插值及第14条 finish，全部通过协议与几何预检；没有真实动力学、模型调用、ONNX 或物理评分，不等于重新复现成功率。

## 对 wiki 的映射

- [HUA 详情](../../wiki/entities/humanoid-use-agent.md)：S2 JSON 决策、HUA-5P 50 Hz 参考跟踪与1 kHz PD、独立物理 replay。
