# HenryHuYu/DiffPhysDrone：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HenryHuYu/DiffPhysDrone
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`src/setup.py`、`src/quadsim.cpp`、`src/test.py`、`env_cuda.py`、`model.py`、`main_cuda.py`（提交 `271936190b5c2a5e760230e718fa6b167718a5bf`）。
- **通读：** 已完成
- **核对的提交：** `271936190b5c2a5e760230e718fa6b167718a5bf`
- **README：** https://github.com/HenryHuYu/DiffPhysDrone/blob/271936190b5c2a5e760230e718fa6b167718a5bf/README.md
- **维护方短描述：** Published on Nature Machine Intelligence! The first real robot(quadrotor) based on differentiable physics training.
- **文档段落：** 论文与演示、Python/CUDA 环境配置、CUDA 算子编译、单机/集群训练、评测说明与引用信息
- **核对结论：** 该仓库为《Nature Machine Intelligence》2025 论文《Learning vision-based agile flight via differentiable physics》的训练代码，实现了一套基于自定义 PyTorch CUDA 扩展（`quadsim_cuda`：`quadsim.cpp`、`quadsim_kernel.cu`、`dynamics_kernel.cu`）的可微四旋翼物理仿真与深度图渲染器。策略网络 `Model`（`model.py`）由 3 层卷积视觉主干、`GRUCell` 时序隐状态与线性控制头组成，接收随机生成的几何障碍物深度图（`Env.render`）和状态向量，输出推力/速度预测并经自定义反向梯度衰减算子（`GDecay` / `RunFunction`）沿展开轨迹（默认 `timesteps=150`）直接通过物理动力学反传训练；入口为 `main_cuda.py` 配合 `configs/single_agent.args` 与 `multi_agent.args`。仓库未提供开源许可证文件，且 README 说明跨仿真验证代码与 `eval.py` 需另从 GitHub Release 补充下载（当前主树不含 `eval.py`）。
- [README.md](https://github.com/HenryHuYu/DiffPhysDrone/blob/271936190b5c2a5e760230e718fa6b167718a5bf/README.md)
- [main_cuda.py](https://github.com/HenryHuYu/DiffPhysDrone/blob/271936190b5c2a5e760230e718fa6b167718a5bf/main_cuda.py)
- [env_cuda.py](https://github.com/HenryHuYu/DiffPhysDrone/blob/271936190b5c2a5e760230e718fa6b167718a5bf/env_cuda.py)
- [model.py](https://github.com/HenryHuYu/DiffPhysDrone/blob/271936190b5c2a5e760230e718fa6b167718a5bf/model.py)
