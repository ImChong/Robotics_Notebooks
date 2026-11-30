# worldphy-reward：官方实现

- **官方仓库：** https://github.com/chuziyuan139/WorldPhy
- **核对日期：** 2026-11-30
- **源码版本：** 379d5db90b48ec952ae1c967561d8d57b56b0376
- **核对范围：** 官方 README 的运行入口、主评测程序、关键算法入口及输出协议；未执行 GPU 推理或仿真。
- **通读：** 已完成

`evaluation/evaluate.py` 主流程对齐 task ID、调用 `worldphyreward/inference/score.py` 三次并聚合 CSV 与逐视频 JSON。README 给出 GPU、权重和数据分发入口，Apache-2.0 范围以仓库声明为准。
