# Touch in the Loop 官方仓库

- **类型：** repo
- **代码：** https://github.com/bl9cksheep/touch-in-the-loop-code
- **固定提交：** [a1711e46d30e01c9d6d1a3e0dc89883950979ad0](https://github.com/bl9cksheep/touch-in-the-loop-code/tree/a1711e46d30e01c9d6d1a3e0dc89883950979ad0)
- **论文：** [2612.13532v1](../papers/touch-in-the-loop.md)
- **项目：** https://bl9cksheep.github.io/touch-in-the-loop/
- **许可：** Apache-2.0，第三方组件另见 [THIRD_PARTY.md](https://github.com/bl9cksheep/touch-in-the-loop-code/blob/a1711e46d30e01c9d6d1a3e0dc89883950979ad0/THIRD_PARTY.md)。
- **核对范围：** 2026-12-30，固定提交目录树、README、模型与采集文档、LICENSE、第三方声明、模型/采集 Python 源文件及原仓测试；不含原始数据归档、模型二进制权重或插图 PDF/SVG；与先前记录的 e209db49f39b37399d5597fb79f370c742e53c8a 区分。

## 发布增量与入口

- [模型说明](https://github.com/bl9cksheep/touch-in-the-loop-code/blob/a1711e46d30e01c9d6d1a3e0dc89883950979ad0/docs/architecture.md)：`TouchCompass(ModelConfig())`，WAM、CRAC、SIM 独立模块，输入为预编码 latent/文本特征。默认 30 层，meta 示例报告 6,766,762,014 参数；训练、推理调度、预训练检查点仍待更新。
- [采集说明](https://github.com/bl9cksheep/touch-in-the-loop-code/blob/a1711e46d30e01c9d6d1a3e0dc89883950979ad0/docs/hephaestus.md)：`hephaestus --help`、preflight / record / import / check / replay / review / export。采集按设备序列号绑定、独立采样与写入，原始状态与夹爪请求/实测分开，输出 NPZ 与 index.json。Python 3.10+；模型额外依赖 torch 2.7，采集依赖 NumPy/SciPy/OpenCV，真机另需设备 SDK。
- 复查：24 个 Python 文件 AST 解析；7 个原仓单元测试通过（review 字段、legacy reader、Modbus 模拟、4 个模拟遥操作测试）；合成七路数据检验状态/动作的 N 与 N−1、下一步动作位置、20 ms 可用延迟和 QC。未运行 PyTorch/OpenCV 及需写完整 episode 的测试，未接真机。
