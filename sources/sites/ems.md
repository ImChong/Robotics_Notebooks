# EMS 项目主页与代码

- **类型：** site / repo
- **项目页：** https://energy-based-model.github.io/ems/
- **代码：** https://github.com/energy-based-model/ems
- **论文：** https://arxiv.org/abs/2612.07853
- **核对版本：** main `7fc2dc1f4a980f865cfa423bdfa2f25dce18e36b`（仓库最近推送 2026-12-07）。
- **许可：** GitHub 识别 Apache-2.0；IRED 子目录 MIT 与 CompDiffuser 子目录 LICENSE 分开保留，上游数据/依赖单独核查。
- **核对范围：** 官方主页、根 README、PointMaze README、固定提交完整文件树；阅读 EqM、EBM、samplers、最短路 infer 与拼接 planner 实现。未运行训练或硬件试验，当前核对环境无 PyTorch。
- **通读：** 已完成

## 实际开放边界

- reasoning 含四类任务的 train/eval/config；数据需从 compositional_reasoning / Google Drive 获得，填字需预计算线索嵌入。
- planning/ired-eqm 含最短路数据生成、训练与推理，公开代码中规定默认 checkpoint 路径但未见预训练权重。默认推理报告 110 次 refinement NFE，另外一次最终评分。
- planning/compeqm 含 OGBench PointMaze 拼接训练/评测、固定 hdf5 测试题、下载脚本；Python 3.10 / CUDA PyTorch，需独立环境。没有看到论文完整轨迹 Ghugare 基准的独立实现目录或现成权重。
- 源码 `reasoning/eqm.py` 不向网络传入 gamma，`samplers.py` GD 通过 autograd 对候选求梯度；`planning/compeqm/planner.py` 使用邻段更新、端点钉住与 overlap_scores 选择，符合论文。

**对应论文归档：** [EMS v1](../papers/ems-arxiv-2612-07853.md)。
