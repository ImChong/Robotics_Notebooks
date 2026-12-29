# OmniEEG-Bench 官方实现核查

- **代码：** [ncclab-sustech/omni-eegbench](https://github.com/ncclab-sustech/omni-eegbench)
- **固定版本：** [9c6a9196](https://github.com/ncclab-sustech/omni-eegbench/tree/9c6a9196087d877aa1f3fef9327d111c9146615c)
- **论文：** https://arxiv.org/abs/2606.00815
- **许可：** 根文件树未见 LICENSE；公开源码可读不代表有明确再分发许可。
- **核对范围：** 固定树 340 项，Readme.md 完整模型接入指南，main.py、models/factory.py、data/zarr_split.py、data/zarr_dataset.py、两份配置；AST 静态解析。无独立完整自包含 benchmark 数据与权重下载包，配置指向本地绝对路径和各模型上游权重。
- **通读：** 已完成
- **核验日期：** 2026-12-29

实际入口 `python main.py configs/xxx.yaml` → load_config → main 多种子 → _main_single_seed 生成/复用 HDF5 index 或 Zarr manifest → _build_loaders → run_one_model → factory.get_model 与 setup_training_mode → train/evaluate 或 ZS evaluate_embed_nn → summary.json → leaderboard_utils。当前 cross-subject 线性探针 YAML 默认 Zarr、ExoEEG_WalkStop_0515、40个/subject_label且 apply_to=train、种子42/10/5、30 epoch、batch128；源码实际用训练子集，不把论文「all subsequent splits derive」说成代码必然做相同顺序。zero-shot validation gallery；数据路径 /eeg-h5-files/... 为原实验环境，不是即取即用公开缓存。未下载各模型、不执行训练。

- [论文通读](../papers/omnieeg-bench-arxiv-2606-00815.md)
