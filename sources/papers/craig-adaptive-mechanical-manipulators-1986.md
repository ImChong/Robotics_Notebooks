# Adaptive Control of Mechanical Manipulators

- **作者：** John J. Craig、Ping Hsu、S. Shankar Sastry。
- **版本：** UC Berkeley Electronics Research Laboratory，ERL-86-3，1986-01-07。
- **原文：** [UC Berkeley 技术报告 PDF](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1986/Archive/ERL-86-3.pdf)；扫描 PDF 25 页，SHA-256 `23087356acaab20efe9ac5582858ca8fa05f8c90556da651a1e756ef50cead31`。对应 ICRA 论文 DOI [10.1109/ROBOT.1986.1087661](https://doi.org/10.1109/ROBOT.1986.1087661)；本次阅读的是技术报告。
- **通读：** 已完成
- **核对范围：** §§1–10，重点为已知／未知参数建模 (§3)，计算力矩结构 (§4)，闭环误差与惯量有界性 (§5)，滤波误差、参数更新与边界重置 (§6)，参数收敛的激励条件 (§7)，两连杆仿真 (§8、图 2–8)。报告结论 (§9) 把实际机械臂实现列为后续工作，不能从该报告认领实机验证。
- **边界：** 不把该报告的滤波误差更新称作 RLS，也不把 Slotine 与 Li 后续不需实际关节加速度的推导当成此实现。未核得同一实验版本的公开代码。
