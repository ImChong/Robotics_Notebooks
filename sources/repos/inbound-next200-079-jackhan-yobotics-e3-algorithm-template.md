# Yobotics HumanoidE3 外接算法模板（LCM）｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/JackHan-Sdu/Algorithm_Template_For_Developer/blob/6b7243c43823718a834dc4b1db79c59366242d8d/README_zh.md>
- **核对范围：** 固定中文 README 的基类、LCM 收发线程、21 维动作、MuJoCo 验证与部署风险。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

README 将状态接收、可设频率的策略推理和 500 Hz 发令分成不同环节；21 维关节顺序示例要求与具体模型映射并核对。

## 工程应用与适用边界

先在文档给出的 MuJoCo 路径验证收发接口、关节映射和时钟，检查输出范围，再评估是否进入真实设备流程。

例子中的 50 Hz 是配置备选而不是所有算法固定值；不能据 README 推断真实机上的尾延迟或模式切换安全。
