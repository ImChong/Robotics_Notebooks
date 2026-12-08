# adobe-research/ASimpleWAM FAR｜官方训练、推理与评测源码

- **链接：** <https://github.com/adobe-research/ASimpleWAM>
- **固定版本：** `b8e56f59ed49cf2e793535f7cb925e872d516eae`，核对范围为 `FAR/`，不含独立工作 `L1FT/`。
- **核对范围：** 根 README、Adobe Research License、FAR README、模型与策略前向实现、评测入口和检查点资源清单。
- **通读：** 已完成
- **授权：** Adobe Research License 限非商业研究，不等于 OSI 开源；第三方预训练底座另有条款。
- **模型：** <https://huggingface.co/haodongli/FAR>
- **Wiki：** [FAR](../../wiki/entities/paper-a-simple-world-action-model.md)。

公开 `FAR/eval.py` 依据案例清单选择仿真适配器；`far/policy.py` 的 `Policy.step` 在队列耗尽时调用 `predict_chunk`，动作反归一化后先入队一个执行前缀。`far/model.py` 的 FAR 组合冻结编码器和 ActionHead。论文中的硬件加速不应当作默认公开接口的性能，也未在本次运行仿真、权重或实机。
