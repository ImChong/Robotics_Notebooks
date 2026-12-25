# facebookresearch/jepa — V-JEPA 2024 官方实现

- **类型：** 官方源码
- **代码：** <https://github.com/facebookresearch/jepa>
- **核对版本：** `51c59d518fc63c08464af6de585f78ac0c7ed4d5`
- **许可证：** CC BY-NC 4.0
- **核验日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** README 全文、LICENSE、app/main.py、app/vjepa/train.py、src/masks/multiblock3d.py、src/models/predictor.py、configs/pretrain/vith16.yaml；静态核查。

README 有 ViT-L/H/H384 预训练 checkpoint 和下游 K400、SSv2、IN1K、Places205、iNat21 probes；`python -m app.main --fname configs/pretrain/vitl16.yaml --devices cuda:0` 本地启动；评测 `python -m evals.main --fname ...`。路径需用户配置自己的视频数据，CSV标签预训练忽略。
训练 `forward_target` 完整 clip、LayerNorm、mask targets，`forward_context` encoder + predictor，`loss_fn` 对 mask 逐项 mean(abs(error)**loss_exp)/loss_exp；标准配置 loss_exp=1.0、reg_coeff=0.0；反传更新 online encoder/predictor 后 EMA 更新 target。未执行 GPU 训练或下载权重。

## 对 wiki 的映射

- [项目详情](../../wiki/entities/paper-vjepa.md)
