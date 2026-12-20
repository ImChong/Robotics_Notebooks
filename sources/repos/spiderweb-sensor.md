# spiderweb-sensor（论文配套源码）

- **仓库：** [slee000/spiderweb-sensor](https://github.com/slee000/spiderweb-sensor)
- **核对版本：** [76daa0afb03220de1a4ec0be111c2576b35cbca1](https://github.com/slee000/spiderweb-sensor/tree/76daa0afb03220de1a4ec0be111c2576b35cbca1)
- **对应论文：** [Advanced Science e78928](../papers/spider_web_soft_sensors_advs_78928.md)
- **核对范围：** 根 README、Arduino 读数循环、Python 分类与回归入口及模型配置、CSV 数据目录、MATLAB/SOFA 仿真入口说明；静态核对，未运行实物与训练。
- **通读：** 未完成

`Codes/Arduino/Sensing_code_/Sensing_code_.ino` 通过串口输出电阻。指尖与七电极主实验的通道数不能混用。Python `Train_.py`、`Test_.py` 需填写数据及模型路径；测试输出 CSV。仿真 README 指向 `mesh_import.m`、`sensitivity.m`、`web_optimization_analysis.m`，将仿真分类器描述为 LSTM，而论文 §4.7.1 写 GRU，复现实验前需按固定入口核对，不能假定配置完全一致。未见根目录许可证文件或预训练权重。
