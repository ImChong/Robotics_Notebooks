# Watch Your Step: Anticipated Perception for Humanoid Locomotion

- **类型：** paper
- **作者：** Matthias Heyrman, Chenhao Li, Ioannis Dadiotis, Marco Hutter
- **机构：** ETH Zürich, Robotic Systems Lab；Chenhao Li 另属 ETH AI Center
- **提交日期：** 2026-10-21（arXiv v1）
- **原文：** [arXiv v1](https://arxiv.org/abs/2610.29612v1) · [PDF](https://arxiv.org/pdf/2610.29612v1) · [HTML](https://arxiv.org/html/2610.29612v1)
- **通读：** 已完成
- **通读日期：** 2026-12-03
- **覆盖范围：** 8 页，摘要、§I–VI、算法 1、图 1–5、表 I–III 与参考文献。PDF SHA-256：`808b909a1e15da5f755dbfc71a765dc60e6e8210eccdb9c92fa52277c79b476d`。
- **项目页：** <https://leggedrobotics.github.io/watch-your-step/>
- **代码：** <https://github.com/leggedrobotics/foothold-prediction-model>
- **入库日期：** 2026-10-23
- **一句话说明：** 通过预测下一步足点，只从高程图提取相关局部区域，减少人形机器人感知式行走策略的输入冗余。
- **沉淀到 wiki：** [Watch Your Step](../../wiki/entities/paper-watch-your-step.md)

## 全文定位索引

| 位置 | 核对内容 |
|------|----------|
| §I–II | 区分感知筛选与显式落足规划；PPO 控制 29 DoF G1，仿真 200 Hz、控制 50 Hz |
| §III-A/B、图 2 | 当前本体状态预测未来两次实际触地；以落点为中心取地形块，Actor 不接收全图，Critic 训练时接收全图 |
| §III-C/D、算法 1、表 I | 固定足点冷启动、按当前策略采样并从头拟合预测器；地形难度与躯干向上辅助力课程同步推进 |
| §IV-A/B、图 3、表 II | 五种子课程曲线及行走、走廊比较；方向位移比与跌倒率分开统计 |
| §IV-C、图 4 | G1 零样本越障实拍和速度轨迹；包括超出训练分布的沟隙与落差，不是按任务统计的真机通过率 |
| §IV-D、图 5、表 III | 对比预测窗口和 CNN；更远触地点不必然更有用，预测误差也更大 |
| §V–VI | 局部观测的盲区、连续地形收益有限、阶梯走廊全图基线占优；直接从深度取得局部观测仍是未来工作 |

## 复现边界

训练、回放和评估见官方 GitHub 固定版本；演示权重不等于论文最终权重。浏览器演示、仿真指标和真机零样本演示分别记录，不互相替代。

## 关联来源

- [项目页归档](../sites/watch-your-step.md)
- [官方代码归档](../repos/foothold-prediction-model.md)
- [论文实体页](../../wiki/entities/paper-watch-your-step.md)
