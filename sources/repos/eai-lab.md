# EAI-Lab：具身智能教学仿真实验室

- **原文：** [https://github.com/8cheh/EAI-Lab](https://github.com/8cheh/EAI-Lab)
- **固定版本：** `ebc9e218f72301c1f373ba353e6ed0eded90c67c`（2026-12-28 核查）
- **核对范围：** README、LICENSE、架构文档分层及数据接口、E2E ML 报告结果、Extra Verification、原 main/lab/engine/simulator/dataset/trainer/rl 核心入口及推理代码，核对当前推荐配置与历史验收差异。
- **通读：** 已完成
- **验证：** 实际导入原 dataset.build_arrays 对合成帧执行四种观测维度模式（13/19/32/38）及 7 动作维数，检查相对向量，4/4 通过；未运行完整 Windows Godot、MuJoCo 训练或真实机器人。MITNC-1.0 为自定义许可，非 OSI 开源。

## 核心一手资料

- [README](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/README.md)
- [架构](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/Docs/Architecture.md)
- [E2E 验收](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/Docs/E2E_ML_Report.md)
- [附加验收](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/Docs/Extra_Verification.md)
- [入口](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/PythonBackend/main.py)
- [门面](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/PythonBackend/app/lab.py)
- [数据](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/PythonBackend/app/learning/dataset.py)
- [训练](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/PythonBackend/app/learning/trainer.py)
- [物理循环](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/PythonBackend/app/simulation/engine.py)
- [PPO](https://github.com/8cheh/EAI-Lab/blob/ebc9e218f72301c1f373ba353e6ed0eded90c67c/PythonBackend/app/learning/rl.py)

## 知识映射

- [EAI-Lab：具身智能教学仿真实验室](../../wiki/entities/eai-lab.md)
