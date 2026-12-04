# PACE | 进度条件化 VLA 公开实现

- **原始仓库：** [Fei-Ni/PACE @ ca60b5a](https://github.com/Fei-Ni/PACE/tree/ca60b5a5a635b6eea42fee7aae42fa1dfbe3758e)，根许可证 MIT；第三方依赖另见 `THIRD_PARTY_NOTICES.md`。
- **权重：** [PACE-LIBERO @ 9332d90](https://huggingface.co/spikefly/PACE-LIBERO/tree/9332d90bbd4e2b8927f41fe9df6d633ecdf63ce0) · [PACE-SimplerEnv @ 8919b2f](https://huggingface.co/spikefly/PACE-SimplerEnv/tree/8919b2f0a674f985033e5882c71a07dcb19fdec0)，两个模型卡均标注 MIT。固定版本的元数据为公开、无需申请，均有 `pytorch_model.pt`、配置与数据统计。
- **公开范围：** LIBERO、SimplerEnv（WidowX）模型加载、训练和评测脚本，WebSocket 策略服务、失败日志和进度可视化；未核实论文的真机检查点、真机示范及完整 Progress-Mixture-260K 下载。
- **源码核对：** `examples/LIBERO/model2libero_interface.py` → `deployment/model_server/server_policy.py` → `pace/model/framework/pace.py`；在线检测由 `pace/model/progress/audit.py` 实现，默认短缺分门限 0.4，停滞阈值按 benchmark 校准。回传审计字段不直接修改动作。
- **验证边界：** 检查公开元数据，并运行固定提交自带的 CPU 审计测试（10 通过、1 个依赖 Torch 的投影测试跳过）；未下载大检查点、执行模拟器或接真机。
