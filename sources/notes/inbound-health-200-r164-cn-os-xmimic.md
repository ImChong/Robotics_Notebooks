# xMimic：一手资料复核

- **原文：** <https://github.com/Open-X-Humanoid/xMimic/blob/0385122a232279210e941c7bb28da6a0bbb42356/README.md>
- **核对范围：** 官方 README 从动作预处理、重定向、策略训练到仿真/部署。
- **通读：** 已完成

仓库区分动作转成供训练用的最大坐标表示和部署时的 ONNX 产物；MuJoCo 入口另用 xSIM_MUJOCO。

代码路径不能当作某个动作的实机成功率；保持骨架、关节顺序和节拍的原配置再做受控验收。
