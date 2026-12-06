# GNN-Transformer：PM2.5 论文官方实现

- **仓库：** [1363285316/GNN-Transformer](https://github.com/1363285316/GNN-Transformer)
- **版本：** [747c8839](https://github.com/1363285316/GNN-Transformer/tree/747c88390c3c649d13951f38e5b3da5e59bd0cc4)
- **代码许可：** Apache-2.0，见固定提交的 LICENSE。输入数据另遵来源条款。
- **通读：** 已完成
- **核对范围：** README、LICENSE、requirements、main.py、exp/exp_start.py、data/data_loader.py、graph.py、models/model.py 与 utils/metrics.py；识别预选城市数据、训练/测试入口和误差输出。
- **对应节点：** [GNN–Transformer PM2.5 预测](../../wiki/entities/paper-pm25-gnn-transformer.md)

从仓库根目录运行 `python main.py` 是源码的训练及测试入口，不是完整复算所有论文表格的已验证命令。随附 CSV、风场、海拔和城市表，未见完整的 40 城筛选脚本或论文全部评测产物。本次静态核对，未重训模型。
