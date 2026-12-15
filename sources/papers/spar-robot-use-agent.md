# Scaling Native Robot Control in Foundation Models from Pre-Training to Real-Time Deployment

- **原始链接：** <https://manyuan97.github.io/spar/>
- **通读：** 已完成
- **核对范围：** 作者发布材料与可查的实现入口。未执行评测或硬件实验。
- **证据边界：** 技术报告表 3：9B Fast 在 LIBERO-2000 为 99.55%，LIBERO-Pro 为 80.25%；单 5090D 的 92–176 ms 取决于相机和平台。 LIBERO 有域内训练，单步不等于回合；README 的公开子集不等于报告里的完整私有或未发布训练语料。
- **补充材料：** <https://github.com/manyuan97/spar/blob/main/assets/paper/SPAR_Technical_Report.pdf>
- **源码坐标：** <https://github.com/manyuan97/spar/blob/main/examples/eval/eval_libero.py>
- [对应详情](../../wiki/entities/spar-robot-use-agent.md)
