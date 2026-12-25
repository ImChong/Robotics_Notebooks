# Ego2Dex 官方部分开源实现

- **类型：** repo
- **链接：** https://github.com/robbyant-research/Ego2Dex
- **项目页：** https://robbyant-research.github.io/Ego2Dex/
- **论文：** https://arxiv.org/abs/2612.39252v1
- **版本：** baf23c5dda89f4e99b7d3811c5a5232ae5a193d6（2026-12-25 核对 main）
- **许可：** 原创代码 Apache-2.0；pyproject 声明 Apache-2.0 AND MIT，第三方 OpenWAM、Wan、dex-retargeting 及手模型资产按各自 NOTICE/许可；非代码资源许可需独立核对。
- **核对范围：** README 训练/评测/数据/复现实验协议、docs/articulation.md、pyproject、训练入口、VAE/codec、flow loss 与联合采样、D68→D82 转换、HTTP policy server/client、三基准执行入口及重定向入口。
- **通读：** 已完成

## 资源边界与接口

- Linux / Python3.10 / torch2.9.1+cu128、transformers4.57.3、原生 BF16 GPU。完整策略 trainer 仅支持 dexjoco/bench2dex/bidex100 和 scratch/ego 初始化，不是公开的人数据预训练入口。官方 checkpoints **not yet public**，scratch 也需要 Articulation VAE；Ego 需要已预训练 checkpoint。数据来自三个 benchmark 公开外部仓库，非公开 1200 h 人语料未发布。
- `python -m ego2dex.retargeting` 输入 [N,21,3] 米、腕原点、左手需镜像，初始化 IK/几何约束 refine，输出各手 qpos rad、joint_names、tips_m、valid。
- `python -m ego2dex.training.articulation` 接收自有 aligned NPZ 与 config。公开 trainer 用自重建、KL 及可选 posterior mean MSE；不实现论文完整16跨手解码与 FK 几何目标，不能称为完整原始 VAE 复现。
- `torchrun ... -m ego2dex.training.train` → build_training_dataset / WindowSampler / Collate → Ego2DexPolicy.forward → flow loss → AdamW/FSDP2 → step-NNNNNN/hf_ckpt，恢复还需 training/ 目录。
- `python -m ego2dex.evaluation.serve --checkpoint ... --port 8000` → POST /predict。输入单条 RGB uint8 H×W×3、文字、68D状态与68D掩码、手型、benchmark、seed；外部 D68 两腕各7位置/xyzw+两手各27 padded slots。PolicyTransform.prepare_state 变成82D（两腕各9，两手各32 FAAS），`sample_joint` 生成 [B,32,82]，PolicyCodec 解码两手原生角并还原绝对腕位姿，`decode_actions` 返回 [B,32,68]；BiDex最多4条 microbatch，其余1条。不是68个真实关节。
- 模拟器端入口 `ego2dex.evaluation.{dexjoco,bench2dex,bidex100}` 使用 PolicyClient，分环境安装；DexJoCo每5个30Hz tick发请求、延迟3 tick、重叠混合，Bench2Dex首16步20Hz，BiDex全部32步25Hz。
- README 作者重训 seed42：DexJoCo scratch50.1→ego58.9，Bench2Dex26.6→32.5，BiDex27.98→31.33；Bench2Dex 公版修正任务指令、task43物体速度、task76一条示范、task27球顺序评分，非论文完全同版本；BiDex重训8GPU（论文16），保持global batch512。不是独立复现。
- 本次环境未安装 PyTorch/CUDA 权重，未跑策略或真机；代码语法检查与静态路径核对不代表成功率复现。

- [论文档案](../papers/ego2dex_arxiv_2612_39252.md)
- [项目页档案](../sites/ego2dex.md)
- [实体](../../wiki/entities/paper-ego2dex.md)
