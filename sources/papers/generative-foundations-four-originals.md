# 生成式模型四种结构的一手论文

- **通读：** 已完成
- **范围：** 以下各原论文中对应密度结构、训练与采样的小节；非全篇或机器人实验复现。
- **VAE：** [Kingma 与 Welling，AEVB v11 §2.1–2.4](https://arxiv.org/pdf/1312.6114v11)，ELBO 与重参数采样，PDF SHA-256 bdcb63b79ed88f64f8ee2d43a721930d01dde5441a4dba20ecaa2342b34e017c。
- **GAN：** [Goodfellow 等，Generative Adversarial Nets v1 §3–4、算法 1](https://arxiv.org/pdf/1406.2661v1)，区分理想极小极大目标和非饱和生成器替代，PDF SHA-256 ff5819e3a7b713c3bd3107b7de3d51fe0a347aa5d8444f0efdcf2345ef0a8b63。
- **正规化流：** [Dinh 等，Density Estimation Using Real NVP v3 §3](https://arxiv.org/pdf/1605.08803v3)，变量替换、仿射耦合、逆变换与三角 Jacobian，PDF SHA-256 b80d619f41d7e7fe537907bdb6029d8b6c20e6b454e1331f3271c9550e4424d6。
- **扩散：** [Ho 等，DDPM v2 §2–3、算法 1–2](https://arxiv.org/pdf/2006.11239v2)，前向固定加噪、噪声参数化的训练目标和逐步逆采样，PDF SHA-256 aee5e07a802e8dfd2a386374c94fd61d1d056cb7e1e0fec4f28e8120ff5d8505。
- **边界：** 原文支持数学划分，不把原论文图像生成质量外推为闭环控制、动作有效性、真实接触或实时性。
