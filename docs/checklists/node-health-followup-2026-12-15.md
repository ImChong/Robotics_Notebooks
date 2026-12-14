# 知识节点健康度复核（2026-12-15）

以主分支 [5fcf48624](https://github.com/ImChong/Robotics_Notebooks/commit/5fcf48624) 为基线，用仓库原有评分器复测交接范围。基线共有 9,298 个图谱节点，其中 9,228 个是 wiki 节点。基线 170 个未满分页全部位于 wiki，100 页为 2/3，70 页为 1/3。

| 本轮结果 | 页数 |
|---|---:|
| 升至 3/3 | 20 |
| 提升但未满分 | 1 |
| 分数持平 | 149 |
| 仍为 2/3 | 90 |
| 仍为 1/3 | 60 |

[170 页逐项记录](node-health-followup-2026-12-15.tsv) 标明实测结果、待补项与证据。引用 12 月 12 日的条目时保留原记录出处。交接中的 115–119 页是可达性预估，尚有可访问论文与源码待通读，最终可达到的数量仍待逐页核定。

## 本轮通过的页面

- [cn-os-bipedal-robot](../../wiki/entities/cn-os-bipedal-robot.md)
- [cn-os-jaka-lumi](../../wiki/entities/cn-os-jaka-lumi.md)
- [cn-os-mechanical-arm-5-0-python](../../wiki/entities/cn-os-mechanical-arm-5-0-python.md)
- [cn-os-mobile-aloha-sim](../../wiki/entities/cn-os-mobile-aloha-sim.md)
- [cn-os-open-dog](../../wiki/entities/cn-os-open-dog.md)
- [cn-os-roban-model-and-sim](../../wiki/entities/cn-os-roban-model-and-sim.md)
- [paper-context-language-models](../../wiki/entities/paper-context-language-models.md)
- [paper-ha-liu-multiple-contact-fall-planning](../../wiki/entities/paper-ha-liu-multiple-contact-fall-planning.md)
- [paper-klasktron-il-adversarial-benchmark](../../wiki/entities/paper-klasktron-il-adversarial-benchmark.md)
- [paper-klasktron](../../wiki/entities/paper-klasktron.md)
- [paper-mend](../../wiki/entities/paper-mend.md)
- [paper-multilinguality-hybrid-attention](../../wiki/entities/paper-multilinguality-hybrid-attention.md)
- [paper-multimodal-legged-aerial-robot-sccm](../../wiki/entities/paper-multimodal-legged-aerial-robot-sccm.md)
- [paper-np-throw](../../wiki/entities/paper-np-throw.md)
- [paper-pai-2003-01197-realisticadversarialdrivingwange](../../wiki/entities/paper-pai-2003-01197-realisticadversarialdrivingwange.md)
- [paper-perchrl-2606-03441](../../wiki/entities/paper-perchrl-2606-03441.md)
- [paper-point-it-strike-it](../../wiki/entities/paper-point-it-strike-it.md)
- [paper-sa-ego-054-ego-pmove-prompt-aware-mixture-of-view-experts-n](../../wiki/entities/paper-sa-ego-054-ego-pmove-prompt-aware-mixture-of-view-experts-n.md)
- [paper-smelt](../../wiki/entities/paper-smelt.md)
- [paper-ultrabert](../../wiki/entities/paper-ultrabert.md)

## 仍待核实的边界

- 原刊导读须核对同篇原刊。Microduck ①–③目前留有厂商资料和文章导读，原刊通读证据尚缺。
- OpenFlyV2 已更新 arXiv v3 评测口径和迁移后的运行入口。正文引用的补充材料与逐试验数据待核对。
- RoboAfford 已按作者项目页校正 DOI。ACM PDF 仍返回 403。
- 三条误配编号已从 Wiki 正式身份字段移除，溯源记录保留旧清单刊号及实际指向。Stanford HEAD 另有带正确 arXiv 编号的既有页面，旧清单入口待统一迁移。
- 历史逐项读取边界可查 [12 月 12 日收尾记录](remaining-331-health-2026-12-12.md)。
