---
type: entity
project_id: gigaworld-0
tags: [vla, world-model, imitation-learning, hmi-opensource-table, project, paper, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2026-12-10
arxiv: "2511.19861"
venue: "2025"
code: "https://github.com/open-gigaai/giga-world-0"
summary: "GigaWorld-0：把视频外观、视角和动作建模与三维高斯场景、系统辨识及规划模块连接，形成服务VLA训练的数据生成流程；已开放训练、推理和模型配置，可核查世界建模如何产出机器人可用数据。"
original: ../../sources/papers/rcl_awesome_wam_2511_19861_gigaworld-0-world-models-as-data-engine.md
sources:
  - ../../sources/sites/gigaworld-0.md
  - ../../sources/repos/humanoid-motion-intelligence.md
  - ../../sources/repos/giga-world-0.md
  - ../../sources/papers/rcl_awesome_wam_2511_19861_gigaworld-0-world-models-as-data-engine.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
---

# GigaWorld-0

[GigaWorld-0](https://giga-world-0.github.io/) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「世界模型、VLA与Agent」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

把视频外观、视角和动作建模与三维高斯场景、系统辨识及规划模块连接，形成服务VLA训练的数据生成流程；已开放训练、推理和模型配置，可核查世界建模如何产出机器人可用数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉语言条件动作策略 |
| IL | Imitation Learning | 从示范学习控制 |
| WM | World Model | 预测未来观测/状态的模型 |
| BC | Behavior Cloning | 监督式模仿基线 |

| WAM | World Action Model | 世界预测与动作生成耦合 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「世界模型、VLA与Agent」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | 世界模型、VLA与Agent |
| 官方入口 | https://giga-world-0.github.io/ |
| 开源状态（据主表） | 以项目页/论文为准；入库时按主表定位归档 |

主表给出的技术定位可压缩为：

> 把视频外观、视角和动作建模与三维高斯场景、系统辨识及规划模块连接，形成服务VLA训练的数据生成流程；已开放训练、推理和模型配置，可核查世界建模如何产出机器人可用数据。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["GigaWorld-0"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 工程实践

1. **先核入口类型**：若是 GitHub/Gitee 仓库，从 README 的安装、训练与部署章节入手；若是项目页/论文，先确认是否已挂代码或权重。
2. **对齐本体与接口**：人形项目需核对关节顺序、控制频率、观测契约与仿真后端（Isaac / MuJoCo 等）是否与本机栈一致。
3. **按主表定位做消融**：主表强调的可分拆实验切口（例如只换重定向约束、只换部署层）应优先验证，避免一上来全链路重训。
4. **记录开源边界**：若仅有权重、Sim2Sim 或说明文档，不要假设训练管线可复现。

| 检查项 | 建议 |
|--------|------|
| 许可与星标时效 | 以官方仓库页面为准 |
| 支持机器人 / 仿真 | 读 assets 与 task 配置 |
| 真机入口 | 查找 SDK、ROS、ONNX/JIT 导出说明 |


## 源码运行时序图

`open-gigaai/giga-world-0` 将训练入口交由 `scripts/train.py`（基于 `giga_train` 调度 `GigaWorld0Trainer`），推理入口由 `scripts/inference.py` 调用 `GigaWorld0Pipeline` 完成单卡或序列并行（SP）视频生成：

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant TR as scripts/train.py
    participant CFG as configs/giga_world_0_video.py
    participant Trainer as GigaWorld0Trainer (giga_world_0_trainer.py)
    participant INF as scripts/inference.py
    participant Pipe as GigaWorld0Pipeline (giga_models)

    alt 模型训练 / LoRA 微调
        Dev->>TR: python scripts/train.py --config configs.giga_world_0_video.config
        TR->>CFG: setup_environment() + launch_from_config(config)
        CFG->>Trainer: 实例化 runners=['giga_world_0.GigaWorld0Trainer']
        Trainer->>Trainer: get_models() 加载 AutoencoderKLWan (冻结) 与 GigaWorld0Transformer3DModel (可选 LoRAPeftWrapper)
        loop 每个训练 batch
            Trainer->>Trainer: forward_step() -> forward_vae() 编码图像与参考帧
            Trainer->>Trainer: edm_loss.add_noise() 拼接 ref_masks 并经 transformer() 预测
            Trainer->>Trainer: edm_loss.denoise() + compute_loss()
        end
    end
    alt 单卡 / 多卡推理生成
        Dev->>INF: python scripts/inference.py --gpu_ids ...
        opt len(gpu_ids) > 1
            INF->>INF: mp.start_processes(_inference_sp) + dist.init_process_group('nccl') + initialize_sequence_parallel_group()
        end
        INF->>Pipe: GigaWorld0Pipeline.from_pretrained() 加载 Transformer / Text Encoder / VAE / LoRA
        loop 遍历数据列表
            INF->>Pipe: pipe(prompt, negative_prompt, image=input_image, ...)
            Pipe-->>INF: 返回生成视频帧序列 output_images
            INF->>INF: process_index == 0 时拼接网格并 imageio.mimsave() 输出 mp4
        end
    end
```

核对源码路径（`open-gigaai/giga-world-0` branch `main`）：`README.md`、`scripts/train.py`、`configs/giga_world_0_video.py`、`giga_world_0/giga_world_0_trainer.py`、`scripts/inference.py`。
## 局限与风险

- **主表是策展摘要**：细节、指标与许可以一手来源为准；本页只做知识库节点与导航。
- **开源状态可能变化**：标为待发布的项目后续可能放码；已开源仓库也可能拆分或迁移路径。
- **不要与同名论文页混淆**：若本库另有 `paper-*` 深读页，以论文页承载方法细节，本实体页侧重工程入口与选型。

## 关联页面

- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [humanoid-motion-intelligence](../entities/humanoid-motion-intelligence.md)
- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [locomotion](../tasks/locomotion.md)

## 参考来源

- [GigaWorld-0 源码归档](../../sources/repos/giga-world-0.md)（<https://github.com/open-gigaai/giga-world-0>）

- [GigaWorld-0 来源归档](../../sources/sites/gigaworld-0.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

- [`sources/papers/rcl_awesome_wam_2511_19861_gigaworld-0-world-models-as-data-engine.md`](../../sources/papers/rcl_awesome_wam_2511_19861_gigaworld-0-world-models-as-data-engine.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2511.19861>

## 推荐继续阅读

- [官方入口](https://giga-world-0.github.io/)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2511.19861)
