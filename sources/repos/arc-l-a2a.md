# arc-l/a2a

- **URL：** <https://github.com/arc-l/a2a>
- **项目页：** <https://arc-l.github.io/a2a/>
- **通读：** 已完成
- **核对范围：** 通读 `arc-l/a2a@32c6346c` 的 `README.md`、`A2A-AffordGen/README.md` 与 `A2A-AffordGen/inference/infer_affordgen.py`（部分开源边界核对：A2A-AffordGen 训练/数据/推理脚本已发布，A2A-Bench 训练集与 A2A-GroundingModel / LIBERO-Object Policy 权重托管于 Rutgers Box，完整 grounding/policy 训练推理集成尚待补充）。

## 运行入口核对

- **提交及入口：** [`arc-l/a2a@32c6346c`](https://github.com/arc-l/a2a/tree/32c6346c847827a3470ed42c355254451e16f97f) · [`README.md`](https://github.com/arc-l/a2a/blob/32c6346c847827a3470ed42c355254451e16f97f/README.md)、[`A2A-AffordGen/inference/infer_affordgen.py`](https://github.com/arc-l/a2a/blob/32c6346c847827a3470ed42c355254451e16f97f/A2A-AffordGen/inference/infer_affordgen.py)
- **核对结果：** 已发布子模块 `A2A-AffordGen` 实现多步点选分割闭环（`infer_affordgen.py` 在图像上叠加半透明绿色掩码，由微调 Qwen VLM 预测下一步点击坐标并交由 SAM3 细化掩码直至收敛）；其余子模块 `A2A-GroundingModel` 与 `A2A-Policy` 目前发布模型权重，端到端训练与真机脚本待发布。
- **对应条目：** [Affordance2Action](../../wiki/entities/paper-aff-2606-04172-affordance2action-task-conditioned-scene-level-affordanc.md)
