# eth-siplab/EgoExoMoCap

> 来源归档

- **标题：** EgoExoMoCap（ECCV 2026 官方代码仓，占位）
- **类型：** repo
- **组织 / 作者：** eth-siplab（Jiaxi Jiang 等；Meta Reality Labs + ETH SIPLAB）
- **代码：** <https://github.com/eth-siplab/EgoExoMoCap>
- **论文：** <https://arxiv.org/abs/2607.15868>
- **项目页：** <https://siplab.org/projects/EgoExoMoCap>
- **许可：** MIT
- **入库日期：** 2026-09-05
- **通读：** 已完成
- **核对范围：** 2026-12-10 复核 `eth-siplab/EgoExoMoCap@99576ed5`（57 files，源码已发布），核查 `README.md`、`main_train.py`、`main_test.py`、`models/model_egoexomocap.py` 与 `networks/egoexomocap.py`。
- **一句话说明：** ECCV 2026 Spotlight 官方源码仓库（MIT）；已发布训练/评测/多视角融合模型与数据预处理脚本，SMPL-H 人体模型需向 MPII 注册获取。

## 入口速查（对齐 README · 2026-09-05）

| 路径 / 命令 | 作用 |
|-------------|------|
| — | **待发布**：无 `requirements.txt`、无 `train.py` / `eval.py`、无数据/权重链接 |

## 项目页 / 源码开放核查（步骤 2.5）

- **状态：待发布** — 仓库已公开（MIT），但实现尚未推送；复现须等待官方更新或联系作者。
- **边界：** 论文方法依赖 Nymeria / EgoHumans、ViTPose、冻结 DINOv3、Aria 标定流；代码落地后预计需对齐上述外部依赖。

## 与本仓库知识的关系

- 论文归档：[`sources/papers/egoexomocap_arxiv_2607_15868.md`](../papers/egoexomocap_arxiv_2607_15868.md)
- 项目页：[`sources/sites/egoexomocap-siplab.md`](../sites/egoexomocap-siplab.md)
- wiki：[`wiki/entities/paper-egoexomocap.md`](../../wiki/entities/paper-egoexomocap.md)
- 姊妹方法（同作者链）：EgoPoser、AvatarPoser、MANIKIN（见 SIPLAB 相关项目页）
