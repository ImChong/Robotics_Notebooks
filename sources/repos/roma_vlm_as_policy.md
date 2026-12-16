# RoMA 官方 GitHub 发布物 / RoMA Official Release Repository

- **仓库：** [vlm-as-policy/RoMA 固定提交 ba319ba](https://github.com/vlm-as-policy/RoMA/tree/ba319ba89e96b3c39543cf869662906fdf916d01)，2026-12-04 核对；[前次快照 36dc488](https://github.com/vlm-as-policy/RoMA/tree/36dc4882c550b235c953d0fa787b7068df2e03f8) 主要为说明和演示。
- **许可：** 仓库与权重模型卡各标 Apache-2.0，不自动适用于第三方素材或假定未发布数据的许可。
- **权重：** [RoMA-27B 固定版本 3360862](https://huggingface.co/h-siyuan/RoMA-27B/tree/336086278fe11521dac72adc2f524754b34a742c)。官方模型 API 显示公开、无需申请，索引列有 20 个 safetensors 分片；未下载完整权重或实测模型。
- **部署与训练：** 查看 [HTTP 模拟器契约](https://github.com/vlm-as-policy/RoMA/blob/ba319ba89e96b3c39543cf869662906fdf916d01/docs/simulator.md)、[闭环 runner](https://github.com/vlm-as-policy/RoMA/blob/ba319ba89e96b3c39543cf869662906fdf916d01/roma/deploy/runner.py)、[vLLM 部署](https://github.com/vlm-as-policy/RoMA/tree/ba319ba89e96b3c39543cf869662906fdf916d01/examples/models/qwen3_8_27b_roma/deploy)及 [ms-swift SFT、veRL GRPO](https://github.com/vlm-as-policy/RoMA/tree/ba319ba89e96b3c39543cf869662906fdf916d01/examples/models/qwen3_8_27b_roma/train) 配方。另有经过补丁的 veRL 入口、动作解析和数据处理工具。
- **数据与接口边界：** 样例是 2 条 SFT JSONL 和 4 条 RL 任务配置，后者为两种参考立方体任务的不同种子。未核实论文所用 5,000 个 SAPIEN 环境程序、6,835 条训练轨迹、生成管线当时已经可下载；正式评测适配器后来补发，见下条。
- **本地验证：** 普通 Python（Pillow 13.0.0）执行原仓 `test_simulator_and_deploy.py`（5 项）及 `test_protocol.py`（6 项），均通过。其中用本地脚本模拟 OpenAI 兼容接口，两轮闭环完成参考抓放，不调用远程模型；没复跑论文、GPU 推理、训练或硬件。
- **关联：** [项目页](../sites/roma.md) · [论文归档](../papers/roma_vlm_policy_arxiv_2611_41797.md)

- **2026-12-16 复核：** [固定提交 4512f8a](https://github.com/vlm-as-policy/RoMA/tree/4512f8acdec27d5f3d1f25fdd220092104fc06ae) 提供 [LIBERO-Pro 评测器](https://github.com/vlm-as-policy/RoMA/tree/4512f8acdec27d5f3d1f25fdd220092104fc06ae/examples/eval/libero_pro) 和 [SAPIEN 多 worker 启动器](https://github.com/vlm-as-policy/RoMA/tree/4512f8acdec27d5f3d1f25fdd220092104fc06ae/examples/envs/sapien)；[数据集入口](https://huggingface.co/datasets/h-siyuan/roma-envs/tree/efad323fa7fa78ca49d4e9dde372d6b2c2a95fe8) 是首批 100 个，不是原训练全量。此次只静态复核使能条件，未重复先前的本地测试。
