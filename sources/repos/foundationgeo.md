# mx-liu6/FoundationGeo｜官方实现

- **仓库：** <https://github.com/mx-liu6/FoundationGeo>
- **核对快照：** [66cf25886b34808405049a8b4579ed9c583a22e9](https://github.com/mx-liu6/FoundationGeo/tree/66cf25886b34808405049a8b4579ed9c583a22e9)
- **许可：** 仓库 MIT；外部依赖与数据各有许可。
- **核对范围：** README、训练/评测入口、`baselines/foundationgeo.py`、`model/v1.py` 的权重构建与推理、几何辅助及 `test/metrics.py`；静态核对，未下载权重或执行网络推理。
- **通读：** 已完成

## 可复现接口与边界

- 训练提供 Stage I / II 各自的启动脚本与配置；需自行准备每个数据集索引、RGB、深度及归一化内参。仓库未附 1,020 万样本或完整模型库。
- [Stage I Base v1.1](https://huggingface.co/mxliu-hku/FoundationGeo-Base-1.1) 与 [Stage II v1.1](https://huggingface.co/mxliu-hku/FoundationGeo-1.1) 有公开入口；README 区分论文提交版 v1 和推荐版 v1.1，不把论文表 2 自动归给 v1.1。
- `start_scripts/Eval/FoundationGeo_Eval.sh` 调用 `eval_baseline.py`（CUDA 路径），后者动态加载 `Baseline.load`，用配置启动数据迭代并汇总 JSON。模型从本地或 HF 的 `model.pt` 读取配置和权重；明确设置 `--version base` 或 `--version v1`。
- 通常不传真值内参；`--oracle` 将真值内参转成水平 FoV 用于后处理，单列结果。评测 wrapper 显式 `apply_mask=False`；`compute_metrics` 依据真值有效区域计算原始米制误差，另有对齐后的相对口径，不能混用。
- 当前评测 wrapper 保存 `resolution_level` 但未传给 `Model.infer`（因此采用模型默认 9）；要比较 token 预算可核对并显式指定 `--num_tokens`。命令的无射线场 ablation 选项引用了快照中不存在的实现，不作为复现入口。
