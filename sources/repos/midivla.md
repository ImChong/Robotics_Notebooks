# MiDiVLA 训练、导出与策略入口

- **代码：** [固定提交 afee2497](https://github.com/Weiyu0726/MiDiVLA/tree/afee2497cba4c2551636a7dd9819ce476bef4e7d)。
- **许可边界：** [THIRD_PARTY_NOTICES](https://github.com/Weiyu0726/MiDiVLA/blob/afee2497cba4c2551636a7dd9819ce476bef4e7d/THIRD_PARTY_NOTICES.md)保留上游 LAPA MIT；未见顶层许可证，不能将 MIT 推及整仓。
- **核对范围：** [train_tokenizer.py](https://github.com/Weiyu0726/MiDiVLA/blob/afee2497cba4c2551636a7dd9819ce476bef4e7d/train_tokenizer.py) 构造多尺度 tokenizer 与 LAQTrainer；[export_bridge.py](https://github.com/Weiyu0726/MiDiVLA/blob/afee2497cba4c2551636a7dd9819ce476bef4e7d/export_bridge.py)使用检查点按偏移配对帧，写入 delta1/2/3；[policy/pretrain.sh](https://github.com/Weiyu0726/MiDiVLA/blob/afee2497cba4c2551636a7dd9819ce476bef4e7d/policy/pretrain.sh)调用 JAX 训练，按尺度配置和 DatasetFactory 读取。
- **开放边界：** [评测接入](https://github.com/Weiyu0726/MiDiVLA/blob/afee2497cba4c2551636a7dd9819ce476bef4e7d/evaluation/README.md)还需要 LAPA evaluator、检查点、视觉 tokenizer 和一致的动作分箱。CPU inspect_batch 是输入结构检查，不是操作性能评测。未核实论文权重可下载；未执行源码。
