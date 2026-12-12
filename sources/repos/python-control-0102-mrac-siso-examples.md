# Python Control 0.10.2 — direct MRAC SISO examples（直接模型参考自适应控制示例）

> 来源归档（repo examples）

- **作者：** Johannes Kaisinger（两份示例均署 2023-07-03）
- **版本：** Python Control Systems Library 0.10.2 官方文档所载代码
- **原文：** [MIT 规则完整示例](https://python-control.readthedocs.io/en/0.10.2/examples/mrac_siso_mit.html)；[Lyapunov 规则完整示例](https://python-control.readthedocs.io/en/0.10.2/examples/mrac_siso_lyapunov.html)
- **核对范围：** 通读上述两份官方技术文档中呈现的完整脚本和说明：`mrac_siso_mit.py` 183 行，`mrac_siso_lyapunov.py` 175 行；核对状态定义、符号、反馈连线、求解调用和曲线数据。无原始实验数据或真机运行。
- **通读：** 已完成
- **入库日期：** 2026-12-12

## 核心边界

- 两份示例采用相同的已知输入方向的一阶仿真对象和参考模型；被控对象的真实参数用于仿真与比较匹配增益，不由控制器在线辨识。两条规则更新的是控制器前馈和反馈增益，属于直接法。
- Lyapunov 示例保留两项增益状态，用参考输入和实际状态分别乘以跟踪误差；MIT 示例另保留两项滤波状态，以滤波后的参考输入和实际状态近似灵敏度相关项。两者均取参考减实际作为误差。
- 均通过 `ct.interconnect` 拼接三个子系统，再用 `ct.input_output_response` 对三种适应增益积分；0.1 秒是构建输出采样时间网格的间距，不代表数字控制器运行频率。本次只做静态代码核对。

## 沉淀到 wiki

- [MRAC 方法页](../../wiki/methods/mrac.md)
