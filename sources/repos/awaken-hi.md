# Awaken-HI 官方 GitHub 仓库（状态归档）

> 历史快照（已被下方2026-12-26更新取代）；截至 2026-11-21 **只有项目介绍和演示素材，并非可运行代码**。

- **类型：** repo
- **官方 URL：** <https://github.com/engineai-robotics/Awaken-HI>
- **项目主页：** <https://engineai-robotics.github.io/Awaken-HI/>
- **论文：** <https://arxiv.org/abs/2611.26420>
- **数据入口：** <https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human>
- **入库日期：** 2026-11-21
- **核对范围：** GitHub 默认分支 README、根目录文件结构、TODO 清单和作者公开的结果表；没有训练/推理/部署入口可读
- **对应详情：** [Awaken-HI](../../wiki/entities/paper-awaken-hi.md)

## 已发布与待发布

| 资源 | README 状态 | 核对说明 |
|---|---|---|
| Technical report | 已发布 | arXiv v1 HTML / PDF |
| Dataset | README 标已发布 | HF 数据卡仅显示一段样例，完整 50k h 不能据此确认 |
| Code including inference code | 待发布 | 仓库 README 未提供 train/infer API 或可运行模型代码 |
| Model weights | 待发布 | 未提供权重入口 |
| Simulation platform | 待发布 | 未提供可运行仿真平台 |

根目录可见 README.md、docs、preview、.gitignore；示例 GIF 与图像不构成推理实现。**不适用源码运行时序图**，也不应虚构训练命令或重建工程依赖。后续新增官方实现后，需先阅读具体入口，再补真实 sequenceDiagram。

## 结果声明

README 对八项单任务、工业上架、家庭整理和新配对泛化分别报 93.75%、90%、80%、90%；对应协议见[论文归档](../papers/awaken_hi_arxiv_2611_26420.md)。


## 2026-12-26 发布状态复核（AWKN-Mark）

固定 commit [8829bff040f42eac303a5f887e7af1262abcc95f](https://github.com/engineai-robotics/Awaken-HI/tree/8829bff040f42eac303a5f887e7af1262abcc95f)。新 README 已明确公开后训练、推理、模型权重及仿真训练/评估接口，RTC training support 仍待发布。读 README 全文与 examples/awaken_mark/README.md、protocol.py、serve.py、client.py、train.py（共553行），仅该 AWKN 专用入口源码，不宣称已通读新版仓全部模型实现。原始 `action_chunk` 函数 AST 提取 CPU 合成6/6检查通过；未加载权重或运行服务器。训练设置 40k、8设备×4、无RTC，每个训练数据统计和本地 split 校验后调用共享 trainer。专用连接为 msgpack→JSON 而非通用服务器；30Hz、50×38，四元数 wxyz、手0/1，shape及finite检查、种子42/1001/42 probe 与SHA256。正式仿真器待开放。HF revision 6ca52550d53d2992c362aa0b64976c80b1ce0d32，权重 Awaken_HI-pretrain 5,405,321,973 B，Awaken_HI-sim 5,405,310,379 B，Apache-2.0；两者附config与norm stats，另需 Qwen3-VL-2B-Instruct。未下载权重，未见单独真机后训练 checkpoint。新资料见 [AWKN-Mark](../../wiki/entities/paper-awkn-mark.md)。
