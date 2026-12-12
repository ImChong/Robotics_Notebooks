# quasi-direct-drive-actuator（双摆线 QDD）

- **核对范围：** 固定提交 5ca10b6e624df3f6ceb780adf208844b6bc8bd64：[README.md](https://github.com/JeongSeoJin/quasi-direct-drive-actuator/blob/5ca10b6e624df3f6ceb780adf208844b6bc8bd64/README.md), [cad-designs.md](https://github.com/JeongSeoJin/quasi-direct-drive-actuator/blob/5ca10b6e624df3f6ceb780adf208844b6bc8bd64/cad-designs.md), [off-the-shelf-list.md](https://github.com/JeongSeoJin/quasi-direct-drive-actuator/blob/5ca10b6e624df3f6ceb780adf208844b6bc8bd64/off-the-shelf-list.md), [test.md](https://github.com/JeongSeoJin/quasi-direct-drive-actuator/blob/5ca10b6e624df3f6ceb780adf208844b6bc8bd64/test.md), [esp-and-arduino-control/C-QDD_impedance_control.ino](https://github.com/JeongSeoJin/quasi-direct-drive-actuator/blob/5ca10b6e624df3f6ceb780adf208844b6bc8bd64/esp-and-arduino-control/C-QDD_impedance_control.ino)；包括三套 ESP/Arduino 样例及 CAD 清单，未运行固件、上传模型、加工或上电。
- **通读：** 已完成

**复核要点：** 当前固定提交删除了旧仓内 STEP 文件，不能再把默认分支称为附带 STEP；CAD 入口以作者 Onshape 列表为准。作者原型测试由独立商业控制器执行，仓库 ESP/Arduino 样例是另一实现路径，二者的采样率、力矩估计和追踪表现不能通用。未见仓库授权文件，公开可阅读不等于可修改再分发。


> 来源归档

- **标题：** Cycloidal Quasi-Direct Drive Actuator
- **类型：** repo
- **作者：** JeongSeoJin
- **链接：** https://github.com/JeongSeoJin/quasi-direct-drive-actuator
- **许可：** GitHub API `license: null`
- **星标（截至 2026-07-25）：** ~48
- **入库日期：** 2026-07-25
- **一句话说明：** 双摆线盘（相差 180°）低减速比 QDD 执行器机械设计；含 Onshape CAD，侧重振动抑制与紧凑结构，非电机电磁设计。
- **公开状态：** 公开 CAD 入口、机械设计文档和示例；未核到仓库再分发许可。
- **沉淀到 wiki：** [cycloidal-quasi-direct-drive-actuator](../../wiki/entities/cycloidal-quasi-direct-drive-actuator.md)

---

## 学习重点

- 双盘相位平衡 → 减小径向振动、改善背隙与力矩密度观感
- 与 [Berkeley Humanoid Lite](../../wiki/entities/berkeley-humanoid-lite.md) 摆线关节对照阅读
- 实体页：[cycloidal-quasi-direct-drive-actuator](../../wiki/entities/cycloidal-quasi-direct-drive-actuator.md)
