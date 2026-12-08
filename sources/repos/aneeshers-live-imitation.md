# Aneeshers/live-imitation｜官方实现

- **类型：** repo
- **链接：** <https://github.com/Aneeshers/live-imitation>
- **固定提交：** `80b95d418603a77c30ae52533fc42230d83374bb`
- **核对范围：** README、教程与 CUDA 说明；`actor.py`、`wire.py`、`episode.py`、`learner/server.py`、`learner/data.py`、IL 实现及相关配置的调用链。
- **通读：** 已完成
- **许可证与发布边界：** 核查时根目录未见 LICENSE，未见公开任务权重或示范数据入口。仓库公开可读，不默认获得商用或再分发授权。
- **论文：** [作者预印本](../papers/live-imitation.md)
- **Wiki：** [Live Imitation](../../wiki/entities/paper-live-imitation.md)

## 运行路径

[固定提交树](https://github.com/Aneeshers/live-imitation/tree/80b95d418603a77c30ae52533fc42230d83374bb) 中，机器人侧用独立连接请求推理和上传回合；回合以 HDF5 存储，训练器接收后更新事件记录。成功回合的人工或重放片段进入 BC，换控制来源时切分窗口。JAX 和定制 CUDA 入口共享 actor。默认策略配置为 20 Hz、预测 5 步、执行 4 步并预取；两张 A40 是论文定制内核的开发目标，不是已验证的任意 GPU 配置。

本地只用合成 NumPy 数组验证了 `wire.send/recv` 的帧传输，未运行训练、GPU 推理或真机。
