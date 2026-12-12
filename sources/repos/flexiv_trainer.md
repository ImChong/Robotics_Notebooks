# flexiv_trainer

> 来源归档（国内具身开源全景）

- **标题：** flexiv_trainer
- **类型：** repo
- **机构：** 非夕科技
- **链接：** https://github.com/flexivrobotics/flexiv_trainer
- **分类：** VLA/操作模型
- **入库日期：** 2026-09-06
- **一句话说明：** 非夕科技 开源项目 flexiv_trainer（VLA/操作模型），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-flexiv-trainer.md`](../../wiki/entities/cn-os-flexiv-trainer.md)

## 开源状态

- **固定提交的许可范围：** 根目录 Apache-2.0；外部训练数据、模型和二进制不由此一并授权。

## 对 wiki 的映射

- [wiki/entities/cn-os-flexiv-trainer.md](../../wiki/entities/cn-os-flexiv-trainer.md)

## 一手资料核对

- **固定快照：** [`0588d778`](https://github.com/flexivrobotics/flexiv_trainer/tree/0588d77804c190f101c6f0ab5dac9268ddcff558)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/flexivrobotics/flexiv_trainer/blob/0588d77804c190f101c6f0ab5dac9268ddcff558/README.md)
- [`pyproject.toml`](https://github.com/flexivrobotics/flexiv_trainer/blob/0588d77804c190f101c6f0ab5dac9268ddcff558/pyproject.toml)
- [`src/flexivtrainer/api/app.py`](https://github.com/flexivrobotics/flexiv_trainer/blob/0588d77804c190f101c6f0ab5dac9268ddcff558/src/flexivtrainer/api/app.py)
- [`src/flexivtrainer/api/routes/training.py`](https://github.com/flexivrobotics/flexiv_trainer/blob/0588d77804c190f101c6f0ab5dac9268ddcff558/src/flexivtrainer/api/routes/training.py)
- [`src/flexivtrainer/jobs/train_policy.py`](https://github.com/flexivrobotics/flexiv_trainer/blob/0588d77804c190f101c6f0ab5dac9268ddcff558/src/flexivtrainer/jobs/train_policy.py)
- [`LICENSE`](https://github.com/flexivrobotics/flexiv_trainer/blob/0588d77804c190f101c6f0ab5dac9268ddcff558/LICENSE)

- **源码要点：** 训练路由把请求交给 RuntimeManager.training，提供开始、暂停、恢复、停止与状态接口；训练任务文件另处理训练过程。 注意训练路由仅封装运行管理器，任务可失败、暂停或尚未落地检查点；页面状态不可替代设备端策略验收。
- **验证边界：** 只检查应用和任务接口，不报告模型训练成功率、外部数据集许可或真机表现。
