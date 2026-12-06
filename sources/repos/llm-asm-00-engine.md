# llm.asm 00-engine · 官方代码与构建入口

- **作者与许可：** Alexey Fateev（alesha-pro）；[仓库 MIT 许可](https://github.com/alesha-pro/llm.asm/blob/4329d9dd47dbe6484dba1863e0409ae3583f8409/LICENSE)，不覆盖第三方模型权重或固件的使用条款。
- **原文：** [00-engine 固定版本](https://github.com/alesha-pro/llm.asm/tree/4329d9dd47dbe6484dba1863e0409ae3583f8409/00-engine) · [根 README 的硬件测量](https://github.com/alesha-pro/llm.asm/blob/4329d9dd47dbe6484dba1863e0409ae3583f8409/README.md)。
- **核对范围：** 2026-12-06 查阅 00-engine README、根 README 对应的旗舰/对照数据、目标配置、UEFI 架构说明和 Linux CLI 的源码、构建、运行及测试入口。只覆盖 00-engine，不把同仓其他子项目混入。
- **通读：** 已完成
- **对应节点：** [llm.asm 00-engine](../../wiki/entities/llm-asm.md)。

以 NASM 2.16.01 和 GNU ld 构建静态 Linux CLI，六项选择的上游 CPU 测试通过；使用的是合成 GGUF 和模拟后端，没有测量显存实占、GPU 推理速度或启动裸机镜像。
