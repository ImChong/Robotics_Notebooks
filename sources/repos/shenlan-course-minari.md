# Minari 官方使用文档与源码入口

- **文档：** https://minari.farama.org/main/content/basic_usage/
- **接口参考：** https://minari.farama.org/main/api/minari_functions/
- **代码：** [0cfe2ae](https://github.com/Farama-Foundation/Minari/tree/0cfe2ae840017b59a0d48edfc137cb525aba8f59)
- **核对范围：** 官方 Basic Usage 文档采集、记录结束、加载及采样范例；核对固定仓库 HEAD 及 README。没有下载参考数据或运行外部仿真。
- **通读：** 已完成

Minari 用 Gymnasium Episode 格式管理经验，环境、数据集版本和许可由各个数据集声明。D4RL 的历史回报归一化、环境版本和向后兼容不能由名字推断。

- **运行时序核对：** [固定提交 0cfe2ae](https://github.com/Farama-Foundation/Minari/tree/0cfe2ae840017b59a0d48edfc137cb525aba8f59) 的 `DataCollector.step；storage/local.py；MinariDataset.sample_episodes`；选择不放回抽样；本次源码核对不涉及实际采集或仿真。
