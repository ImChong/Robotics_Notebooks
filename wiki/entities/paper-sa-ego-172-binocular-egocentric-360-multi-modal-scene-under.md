---
type: entity
project_id: paper-sa-ego-172-binocular-egocentric-360-multi-modal-scene-under
tags: [benchmark, workshop, egocentric-vision, multimodal, awesome-egocentric-vision]
status: complete
updated: 2026-12-12
venue: "ICCV 2025 Workshop & Challenge"
code: https://github.com/x360dataset/x360dataset-kit
summary: "BinEgo-360 是 ICCV 2025 工作坊暨竞赛，基于 360+x 多模态视频数据，分别评测整段场景分类与时序动作定位。"
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/robot-visual-perception.md
  - ../methods/visual-representation-learning.md
original:
  - ../../sources/sites/binego-360-challenge-official-audit.md
sources:
  - ../../sources/sites/binego-360-challenge-official-audit.md
  - ../../sources/papers/sun_awesome_ego_noarxiv_172_binocular-egocentric-360-multi-modal-sce.md
---

# BinEgo-360：双目第一视角与全景多模态场景理解 | Binocular Egocentric-360 Multi-modal Scene Understanding in the Wild

## 一句话定义

ICCV 2025 工作坊暨竞赛利用 360+x 的多视角图像和空间音频，在隐藏测试集上分别检查整段场景分类和片段内动作起止定位。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| CLS | Classification | 每段视频预测一个场景类别 |
| TAL | Temporal Action Localization | 预测动作类别及起止时间 |
| tIoU | Temporal Intersection over Union | 预测与真实动作区间的时间交并比 |
| mAP | Mean Average Precision | 在给定阈值下汇总动作检测精度 |

## 为什么重要

一段视频的环境类别和做过的动作不是同一个目标。全景提供外围线索，第一视角保留操作者看到的内容，声音或双耳时差可在画面不完整时补充证据。本挑战是 [机器人视觉感知](../methods/robot-visual-perception.md) 和 [视觉表征学习](../methods/visual-representation-learning.md) 的离线测试，不评估闭环控制。

## 核心机制

- 组织方使用 360+x 公开数据训练和验证，竞赛评测保留隐藏集。公开数据来源不是 2025 工作坊单独发表的一篇同名论文；底座论文为 *360+x*（CVPR 2024）。
- 数据卡报告 2,152 段、约 857.9 万帧、67.78 小时；视角包括 360°、正向第三视角和双目/单目第一视角。音频、地理天气、文本均在数据说明中，不等于每条赛道使用全部字段。
- TAL 输出视频 ID、类别与起止时间；CLS 只输出整段场景类别。两者的分数不能直接比较。

```mermaid
flowchart LR
  Data["360+x 训练与验证数据"] --> Encode["按视角和模态选择表征"]
  Hidden["隐藏测试视频"] --> Encode
  Encode --> C["整段场景分类：Top-1"]
  Encode --> T["动作时间区间定位：mAP"]
```

## 评测与指标

| 官方基线 | 指标与结果 |
| --- | --- |
| CLS，全视角与模态 | Top-1 80.62% |
| TAL，TriDet + VAD | tIoU 0.50/0.75/0.95 的 mAP 分别为 27.1、18.7、7.0，三点均值 17.6 |

官方页分别列出赛道获奖者。上述数字是组织者基线，不是获奖方案成绩，也不是底座 360+x 开发集 README 的同口径复测。

## 工程实践与源码运行时序图

核对 [官方入口固定源码](https://github.com/x360dataset/x360dataset-kit/blob/7c40ba7acd8db66d57f293458421c01fd12a3efa/run/TemporalAction/eval.py)。工具包以指定特征和参数加载 TAL 检查点；这是公共开发工具包执行路径，不是 Kaggle 隐藏集服务。未下载数据、未运行 GPU 或上传预测。官方数据注明 CC BY-NC-SA 4.0 及禁止再识别、监控和商业使用。

```mermaid
sequenceDiagram
  actor U as 评测者
  participant E as eval.py
  participant D as 验证数据加载
  participant M as 时序动作模型
  participant A as ANETdetection
  U->>E: YAML、检查点、模态和模型配置
  E->>D: make_dataset(test) 与不打乱的批大小 1
  E->>M: make_meta_arch 加载 state_dict_ema
  E->>M: valid_one_epoch 预测动作区间
  alt 本地评测
    E->>A: 依据标注和 tIoU 阈值汇总
    A-->>U: mAP
  else saveonly
    E-->>U: eval_results.pkl
  end
```

## 常见误区与局限

比赛复用 360+x，并不重新定义数据底座；隐藏测试集使公开开发工具不能直接重算比赛基线。两个赛道均为离线感知，不衡量机器人操作。

## 与其他工作对比

360+x 论文介绍数据建设与多项预训练/评测；BinEgo-360 在其公开数据上组织固定赛道和独立隐藏测试，不用相同名字混淆两者。

## 结论

结合全景、第一视角和空间声音的表现应按赛道分别报告，不能用场景分类准确率替代时序区间定位精度。

## 推荐继续阅读

- [组织方竞赛主页](https://x360dataset.github.io/BinEgo-360/)
- [CVPR 2024 数据底座论文](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_360x_A_Panoptic_Multi-modal_Scene_Understanding_Dataset_CVPR_2024_paper.html)

## 关联页面与参考来源

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：可对照认知层的感知评测。隐藏集上的场景分类与动作时序定位是离线理解任务，不是闭环控制成功率。

- [官方挑战赛规则、结果及技术核对](../../sources/sites/binego-360-challenge-official-audit.md)
- [Awesome Egocentric Vision](./awesome-egocentric-vision.md) 清单第 172 项
- [机器人视觉感知](../methods/robot-visual-perception.md) · [视觉表征学习](../methods/visual-representation-learning.md)
