# Roll-JEPA 官方源码（teee000/Roll-JEPA）

> 来源归档（repo）

- **标题：** Roll-JEPA: Compressing the World Without Losing Control
- **作者／维护者：** teee000（Fan Yang 等，天津大学 · 香港科技大学 · 深圳理工大学）
- **类型：** repo
- **原文：** <https://github.com/teee000/Roll-JEPA>
- **主论文：** <https://arxiv.org/abs/2612.37438>
- **项目页：** <https://teee000.github.io/Roll-JEPA/>
- **数据与渲染工具：** <https://modelscope.cn/models/yangfan97/roll_jepa_libero/files>
- **核对提交：** `e8c281cbd64df4fc33ad97173752befaac7a69e2`（较 2026-12-17 快照 `a5cb4fa` 新增基准说明与文档更新）
- **核对日期：** 2026-12-24
- **开源状态：** **部分开源** — 仅发布 LIBERO base（ResNet-18，无图像增强）的完整训练与仿真评测代码及 ModelScope 数据转换工具；未发布增强配方、LIBERO-Plus 评测器、ViT 消融、RoboTwin 2.0 / DexJoCo / Meta-World MT50 代码（均标注 `Code release planned`）、AgileX PiPER 真机代码、模型权重与 `LICENSE`。
- **核对范围：** 浅克隆仓库 `e8c281c`，通读 `README.md`、`benchmarks/{libero,robotwin,dexjoco,metaworld}/README.md`、`configs/libero_unfreeze30_roll_jepa.yaml`、`models/{vision_encoder,policy,losses}.py`、`dataloader/libero_dataset.py`、`utils/training.py`、`train_roll_jepa.py`、`eval_roll_jepa.py`、`eval_parallel_roll_jepa.py`、`scripts/train_eval_roll_jepa.sh`（未运行 GPU 训练或仿真评测）。
- **通读：** 已完成

## 已核验的运行入口与源码结构

1. **数据集与预处理：** ModelScope 托管 6 个文件（`LIBERO-master.zip`、`libero_{goal,spatial,object,10}.zip`、`libero_render_support.zip`，参考转换 2,000 episodes / 338,575 帧 / 677,150 图像）；按 `states[t]` 恢复状态后动作前渲染，避免顺序重放接触漂移。`dataloader/libero_dataset.py` 的 `LiberoJointJEPAProprioDataset` 读取 `robot0_eye_in_hand`（224×224）、7D `proprio` 与全局 `task_id`，返回当前/未来图像、本体状态、两段动作块与掩码。
2. **模型与损失：**
   - `models/vision_encoder.py`：`ResNet18AdapterEncoder`（仅支持 `type=resnet18`）去掉 `avgpool`/`fc`，空间 token 经 `ConcatSelfAttentionAdapter`（`query_num=1`、`depth=3`、`num_heads=8`）压成单 384 维向量。
   - `models/policy.py`：`CNNBPTTPolicy` 含 `task_embedding`/`task_projection`、3×1024 `action_mlp`（dropout 0.08）、`future_action_projection`（注意构造函数先建整块投影以保持早期随机种子初始化顺序，随后替换为 `future_action_chunk_size * action_dim` 的分块投影）与 3×1024 `future_feature_mlp`（dropout 0.0）。`predict_future_feature()` 对 `future_rollout_steps=4` 个动作块递推调用 `future_feature_step()`。
   - `models/losses.py`：`jepa_action_loss()` 用共享编码器分别编码 `pixel_values` 与 `future_pixel_values`，计算 masked L1 的 `current_action_loss` 与 `next_action_loss`，以及按 `future_observation_mask` 掩码的 MSE `future_feature_loss`；全程无 `detach()` / `stop_grad` / EMA。
3. **训练入口：** `scripts/train_eval_roll_jepa.sh` → 先调 `scripts/calculate_joint_stats_roll_jepa.py` 计算归一化统计，再启动 `train_roll_jepa.py`（AdamW fused，FP32 参数 + BF16 autocast，batch 192，45 epochs，1,000 warmup 步 + cosine 衰减至 4e-5；三组学习率 `vision`/`action`/`future_feature` 均为 1e-4，`unfreeze_epoch=30` 前冻结 ResNet-18 骨干并置为 `eval()`）。
4. **评估入口：** `eval_roll_jepa.py`（`LiberoJEPA5BPTTEvaluator`，单进程，每次预测 16 步执行前 9 步）与 `eval_parallel_roll_jepa.py`（`spawn` 多进程分块并发、带 `chunk_timeout` 与增量 `success_rates.json` 汇总）。评估调用 `model(pixel_values, state, task_ids)`（不传 `action_sequence`，故跳过 `predict_future_feature`）。

## 环境与差异记录

- **依赖版本差：** README 注明参考转换使用 MuJoCo 3.3.7、robosuite 1.4.1、Gym 0.26.2，而捆绑依赖列表写 robosuite 1.4.0 / Gym 0.25.2；复现须锁定渲染栈与相机方向。
- **与论文 §5.1 差异：** 公开配置 `configs/libero_unfreeze30_roll_jepa.yaml` 为 `adapter.depth: 3`（README 代码指南明确标注），而论文 §5.1 正文写 LIBERO 为 4 层。
- **许可：** 快照 `e8c281c` 仍未见 `LICENSE` 文件，不可由源码公开推断可再分发。
- **默认路径硬编码：** 公开 YAML 与 `train_eval_roll_jepa.sh` 含 `/root/autodl-tmp/...` 与 `/root/miniconda3/...` 默认路径，复现须按 README 复制并修改本地 YAML/环境变量。
- **参考结果：** Unfreeze-at-30、epoch 44、seed 8 在 LIBERO 四套件达 1,934/2,000（96.70%：Goal 97.6% / Spatial 98.6% / Object 98.6% / Long 92.0%）。

## 交叉链接

- [论文原文归档](../papers/roll_jepa_arxiv_2612_37438.md)
- [项目页归档](../sites/roll-jepa.md)
- [Roll-JEPA 统一论文实体](../../wiki/entities/paper-roll-jepa.md)
