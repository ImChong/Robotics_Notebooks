# Laya-CoreML（Apple Neural Engine 运行时）：一手资料复核

- **原文：** <https://github.com/mizorewww/laya-coreml/blob/98da929a366f56c362f9765098b8fb56d7a9e786/README.md>
- **核对范围：** Python 实现的固定 README：模型包、输出契约、性能和上游关系。
- **通读：** 已完成

Python 社区实现用一个双向前向输出 choice、score 或判断概率；M3 Max 4.98 ms 是短决策中位数。

这不等同 Swift/FluidInference 版本的性能；也不等同移动端 UI 操作端到端时间或生成式吞吐。
