# EngineAI GMR：固定原文核对

- **类型：** 官方仓库
- **固定一手入口：** <https://github.com/engineai-robotics/GMR/blob/71e02c0598f6d6c6fe1514bf1d69bc24e82f801e/README.md> · <https://github.com/engineai-robotics/GMR/blob/71e02c0598f6d6c6fe1514bf1d69bc24e82f801e/scripts/bvh_to_robot.py>
- **核对范围：** EngineAI 分支的 README：支持机型、动作输入、导出、上游和许可；BVH 转换入口与输出字段。
- **通读：** 已完成

此分支显式支持 PM01 与 T800；BVH 路线逐帧给重定向器，导出的 pkl 包含根位姿与关节运动，需按目标模型核对顺序。

输出属于运动参考，不是力矩或可部署策略；未运行 MuJoCo/真机。
