# Grog3D 官方推理实现

> 来源归档（repo）

- **代码：** <https://github.com/facebookresearch/grog3d>
- **固定提交：** [0522624](https://github.com/facebookresearch/grog3d/tree/0522624e62ed656937bc6124c1ad338ef4ed14f0)
- **模型权重：** <https://huggingface.co/facebook/grog3d>
- **在线演示：** <https://huggingface.co/spaces/facebook/grog3d>
- **对应节点：** [Grog3D](../../wiki/entities/paper-grog3d.md)
- **核对：** 2026-12-14（北京时间）。

## 公开范围与静态核对

- 官方公开推理实现、权重和 Space 入口，未核实完整训练管线或训练数据公开。
- Grog3D 主体代码及自身权重为 FAIR Noncommercial Research License；依赖组件与第三方权重各有许可，不据代码公开推断可商用。
- `run.py` 调用 `grog3d.inference.run.main`。官方 `example.py` 展开了单块工作流：`prepare_scene` 提取点云、相机和图像特征，`reconstruct_single` 生成并解码网格，`write` 写出原始与修补后的 PLY；`texture_single` 和 `bake` 可在修补网格上生成材质并输出 GLB。
- README 的公开推理入口建议至少 48 GB 显存；论文附录给出的分阶段峰值不是端到端部署最低配置。未下载权重、运行模型或验证显存。
