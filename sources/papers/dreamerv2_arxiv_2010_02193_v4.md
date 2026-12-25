# Mastering Atari with Discrete World Models

- **类型：** paper
- **原始出处：** [arXiv PDF](https://arxiv.org/pdf/2010.02193v4) · [OpenReview](https://openreview.net/forum?id=0oabwyZbOu) · [作者项目页](https://danijar.com/dreamerv2/)
- **固定源码：** [公开实现 `07d906e`](https://github.com/danijar/dreamerv2/tree/07d906e9c4322c6fc2cd6ed23e247ccd6b7c8c41)
- **核对范围：** 正文 §1–5、附录 A–K（像素 humanoid 与困难探索、与 V1 差异、超参数、消融曲线和 55 游戏分项）；源码入口静态核对，未训练或运行仿真。
- **通读：** 已完成

## 关键证据

表 1 比较 55 款 Atari、2 亿环境步、sticky actions；DreamerV2 的玩家归一化中位数 2.15、裁剪纪录均值 0.28，IQN 为 1.29 与 0.21。表 2 使用稍早版，离散 vs 高斯 42/8/5，KL 平衡 vs 普通 KL 44/6/5（胜/负/平）。附录 A 是 21 维连续动作的像素仿真，不是真机。

对应[统一知识节点](../../wiki/entities/paper-sa-2010-02193-dreamerv2-mastering-atari-with-discrete-world-mo.md)；保留 [RCL 策展归档](rcl_awesome_wam_ref_e1815cc67e6f9fc2bb7e_mastering-atari-with-discrete-world-mode.md) 作为原始收录脉络，不作为论文实验数字的一手来源。

- **2026-12-25 复核：** 再取得 26页 v4 PDF，SHA-256 `037dce26de328dd86ce4ab71dfb54f44513fef49a02f2995a1c05848ccef158f`。前次正文与附录 A–K 核读及原作者源码静态核对仍为依据。
