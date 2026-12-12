# Mechanical MCP（PyMechanical gRPC）（codersag/mechanical-mcp）：一手资料复核

- **原文：** <https://github.com/codersag/mechanical-mcp/blob/c24735666acabecb072852be18238e47f62dc5d1/README.md>
- **核对范围：** 官方 README 的 Mechanical/ACP 依赖、返回值和局限。
- **通读：** 已完成

接口 ok 表示对象创建、作用域设置和回读成功；求解尚未进行时结果可明确标记 solved=false、上限和下限为空。

返回对象不是有限元正确性或模型收敛验证；应独立检查材料、边界条件、网格和求解报告。
