# ActMirror 开放重建框架与 Episode 接口

- **固定版本：** [5393d7c7d9bd2e8a44c1913fa4a3c30299e5ef04](https://github.com/bear-ty/ActMirror/tree/5393d7c7d9bd2e8a44c1913fa4a3c30299e5ef04)，Python package 1.1.0。
- **通读：** 未完成
- **核对范围：** README、START_HERE、Skill、Episode 文档、setup/research、第三方条款、pyproject、CLI inspect/open/audit/seal/pack、delivery load/save、episode_audit verify 与示例数据；未读完所有可选求解器、未运行完整重建、未取得研究视频/模型。主论文已全文通读。
- **许可：** 原代码、文档及合成例子 CC BY-NC 4.0（非商用），FAH 权重研究及非商用约束、SAM3D/MANO须独立获取权限，数据与机器人网格各有条款。无内置模型、研究数据或仿真模型资产；机器人实验是独立下游，不提供全部研究环境与重建结果。

## 运行入口

`tools/setup_reconstruction.py` 配置 Python3.11/3.12、CUDA12.8/PyTorch2.10、Blender、FAH 固定修订；不自动下载私有模型或接收协议。`python -m ego3r.studio doctor` 检查环境。另开多模态 agent，按 START_HERE.md/Skill 输入只读源视频及新 job 路径；CLI open 记录身份/预算，fah_video 可选择 `--model fah --parameters` 生成可回放 MANO 初值，实际求解由 agent 编写，并非固定 pipeline。`delivery.save` 暂存六文件、生成摘要校验哈希，`delivery.load` 检验核心契约，`inspect --blend` 通过 `episode_audit.verify` 独立 Blender 读回。`audit/seal/pack` 记录评审/核对证据；结构检查不等于 review 或任务成功。

Episode v1：scene.blend / scene.json / motion.npz / task.json / quality.json / preview.mp4。t_ns[N] int64，C[N,4,4] OpenCV camera-to-world，K[N,3,3] 像素，source_wh[2]，valid[N,2] 手；对象各自世界位姿[N,4,4]（静态可广播），手顺序读 manifest；一基含端点 frame，数组零基，单位m，接触距离mm；不要对已含父运动的世界位姿重复乘父变换。单一手表示 MANO 或原生 Blender；质量 review 状态与任务 verdict 独立。

## 本地复核 2026-12-31

- Python3.12.16 下 `PYTHONPATH=. python examples/read_push.py` 成功，36帧（18Hz），3物体、3阶段、1交互、80mm位移、19人工构造接触样本。`python -m ego3r.studio inspect examples/push` 成功，no_attached_review。
- Blender4.3.2 `inspect examples/push --blend` 成功：36帧、clock max 4.44e-10s、物体位置误差0、皮肤误差1.49e-8m、19接触、Slider临时副本编辑检查（1/19/36帧），goal unscored、structural_only true；不是从真实视频恢复，也未证明抓取物理正确。
- 原始 unittest discovery 91项，68通过、23因可选依赖跳过，0失败。未下载受许可模型、未调用外部 agent、未跑 HOT3D / MuJoCo 论文实验。
