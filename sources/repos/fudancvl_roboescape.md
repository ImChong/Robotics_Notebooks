# RoboEscape 官方代码 | FudanCVL/RoboEscape Reference Code

- **仓库：** [FudanCVL/RoboEscape](https://github.com/FudanCVL/RoboEscape/tree/3dd809206a3cfd6d7e3f17fd32c1028b47d52246)
- **版本：** `3dd809206a3cfd6d7e3f17fd32c1028b47d52246`（2026-12-03 核对）。
- **许可：** [Apache-2.0](https://github.com/FudanCVL/RoboEscape/blob/3dd809206a3cfd6d7e3f17fd32c1028b47d52246/LICENSE)；第三方模型、场景资产和纹理保留各自条款。
- **论文：** [arXiv v1 归档](../papers/roboescape_arxiv_2612_02012.md)
- **项目：** [官方项目页归档](../sites/roboescape.md)

## 入口与复现范围

- [scripts/procedural_oracle.py](https://github.com/FudanCVL/RoboEscape/blob/3dd809206a3cfd6d7e3f17fd32c1028b47d52246/scripts/procedural_oracle.py) 用参考控制器核对单关，可输出动作日志和多视角视频。
- [scripts/evaluate.py](https://github.com/FudanCVL/RoboEscape/blob/3dd809206a3cfd6d7e3f17fd32c1028b47d52246/scripts/evaluate.py) 启动 [roboescape/serve.py](https://github.com/FudanCVL/RoboEscape/blob/3dd809206a3cfd6d7e3f17fd32c1028b47d52246/roboescape/serve.py) 并运行对应适配器，按回合输出 `verdict.json`；`scripts.analyze` 可分析已有回合。
- Python 3.11、Linux、Isaac Sim 5.1、RTX GPU 及外部资产须准备；运行在线模型还需相应适配器及服务凭证。本次静态检查 README 与两个核心执行入口，未运行评测或下载第三方资产。
