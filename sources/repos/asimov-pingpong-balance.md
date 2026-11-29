# Asimov 1 持拍平衡乒乓球：官方源码与模型

- **作者：** Étienne Chassaing（cetiennec）
- **机构：** 独立维护者（Independent Maintainer）
- **项目与代码：** [Hugging Face 模型仓库](https://huggingface.co/cetiennec/asimov-pingpong-balance/tree/699bf55980579c86d4f76ac6c32ed6f71e523c32)
- **许可证：** 该源码与模型仓库标注 MIT；外部机器人模型及真机数据各按对应仓库条款。
- **版本：** 代码与模型固定为 `699bf55980579c86d4f76ac6c32ed6f71e523c32`；[浏览器模拟器](https://huggingface.co/spaces/cetiennec/asimov-pingpong-balance/tree/f0a9521896f08501b28ff67d38cc6e6067e796f9) 固定为 `f0a9521896f08501b28ff67d38cc6e6067e796f9`。
- **核对范围：** 主 README 全文（安装、标定、控制口径、软硬件边界），MPC 作者说明的仿真协议，真机入口 `albert/run_policy.py` 主线程和检测线程、`albert/common.py` 中的 ObsBuilder、`asimov_pp/estimator.py` 中 BallKF 回放及会话统计脚本。模拟器核对公开文件清单，未执行。
- **通读：** 已完成

## 一手入口与要点

- [README：控制器、结果与部署说明](https://huggingface.co/cetiennec/asimov-pingpong-balance/blob/699bf55980579c86d4f76ac6c32ed6f71e523c32/README.md)
- [真机入口](https://huggingface.co/cetiennec/asimov-pingpong-balance/blob/699bf55980579c86d4f76ac6c32ed6f71e523c32/albert/run_policy.py) · [观测构建与延迟参数](https://huggingface.co/cetiennec/asimov-pingpong-balance/blob/699bf55980579c86d4f76ac6c32ed6f71e523c32/albert/common.py) · [估计器源码](https://huggingface.co/cetiennec/asimov-pingpong-balance/blob/699bf55980579c86d4f76ac6c32ed6f71e523c32/asimov_pp/estimator.py)
- [MPC 说明及仿真对照](https://huggingface.co/cetiennec/asimov-pingpong-balance/blob/699bf55980579c86d4f76ac6c32ed6f71e523c32/docs/mpc.md) · [固定快照的标定文件](https://huggingface.co/cetiennec/asimov-pingpong-balance/blob/699bf55980579c86d4f76ac6c32ed6f71e523c32/albert/camera_latency.json)
- 作者的系统概述与数据卡使用约 105 ms；固定快照的 `camera_latency.json` 保存 115 ms，默认参数由它读入，并可覆写。前者是作者描述的系统量级，后者是该快照的配置，不据此反推每条真实日志实际延迟。
- [真机数据归档](../datasets/asimov-pingpong-albert.md) · [Wiki 详情](../../wiki/entities/asimov-pingpong-balance.md)
