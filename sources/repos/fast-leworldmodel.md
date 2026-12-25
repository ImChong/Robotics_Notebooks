# Fast LeWorldModel（动作前缀并行潜空间规划） 官方代码

- **类型：** GitHub 仓库
- **仓库：** <https://github.com/Yuntian-Gao/Fast-LeWorldModel>
- **核查 commit：** `2fc3bcafa4396804b0a747878dfe0ebcf14b3fcd`
- **许可证：** MIT；HF 模型页标注 MIT，训练数据另核许可
- **论文：** <https://arxiv.org/abs/2606.26217>
- **项目页：** <https://fast-lewm.github.io/>
- **核查日期：** 2026-12-25
- **核对范围：** 官方 README、目录树与上述关键入口源码的调用关系，不运行外部脚本。
- **通读：** 已完成

## 复现入口与边界

训练入口 train.py data=pusht（Hydra，数据为 LeWM H5）；eval.py --config-name=pusht 配 dataset_path/ckpt_path。JEPA.get_cost 编码目标图像后调用 rollout，再 criterion 打分；rollout 将候选 B×S 合并、packed action 拆成 blocks；rollout_steps=1 走 ActionPrefixEmbedder 和 predict，多个 block 段仍循环；可选的一致性分支调用 rollout_action_num_blocks_per_step。HF checkpoint 有公开入口，未下载运行。

## 关联资料

- [论文](../papers/fast_leworldmodel_arxiv_2606_26217.md)
- [项目页](../sites/fast-leworldmodel.md)
- [知识节点](../../wiki/entities/paper-fast-leworldmodel.md)
