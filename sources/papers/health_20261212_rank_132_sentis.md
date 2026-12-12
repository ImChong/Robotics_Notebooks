# A Whole-Body Control Framework for Humanoids Operating in Human Environments（ICRA 2006）：原文核对

- **类型：** paper
- **原始链接：** <https://khatib.stanford.edu/publications/pdfs/Sentis_2006_ICRA.pdf>
- **版本和范围：** sentis，8 页（主文和随附补充材料）
- **PDF SHA-256：** `1f6d56348bad7f4d454974574afad228ac139424a0546dac83c9e136347e57ee`
- **通读：** 已完成

## 方法与假设

§II 的优先级分为约束、任务、姿态；低优先级通过零空间投影保留高优先级目标。

## 实验核对

§III–IV 分开处理非接触运动约束和浮基支撑接触；Fig. 5 的有效惯量演示是仿真，Fig. 10 同样是实时仿真的绕墙伸手示例，不能合并成通过率。

## 证据边界

§V 总结框架而非认证；支撑变化、模型估计和不可行约束还需单独验证。

本记录是文献核对；没有执行上游代码或独立复现实验。
