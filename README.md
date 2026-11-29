# mini-ddpm-mnist

基于 PyTorch 在 MNIST 上从零实现的无条件去噪扩散概率模型（DDPM）。模型包含一个 **4.131M 参数**的轻量 U-Net（$\le 5\text{M}$），实现 **前向加噪（$T=1000$ 线性调度）→ 噪声预测训练→ 完整 1000 步与少步 DDPM / DDIM 反向采样对比** 整条流程。

完整实验分析与原理推导请见实验报告：[REPORT.md](REPORT.md)。

---

## 1. 项目目录结构

```text
mini-ddpm-mnist/
├── core/               # 核心算法模块
├── train/              # 训练脚本
├── assets/             # 验证与评估脚本
├── model/              # 模型权重文件（.pt）
├── outputs/            # 实验产出：Loss 曲线、样本网格、对比图与评估汇总表
├── data/               # MNIST 数据集
├── REPORT.md           # 实验报告
├── requirements.txt    # 项目依赖清单
└── README.md           # 项目说明与复现指南
```

---

## 2. 环境配置

推荐使用 Conda（Python 3.11）：

```bash
conda create -n mini-ddpm python=3.11 -y
conda activate mini-ddpm

# 方式 A：本地仅 CPU 环境
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib tqdm numpy pillow scipy

# 方式 B：云端已预装 GPU 版 PyTorch (2.x) 镜像（避免覆盖 CUDA 版 PyTorch）
pip install matplotlib tqdm scipy
```

---

## 3. 复现步骤

> 以下命令均在项目根目录 `mini-ddpm-mnist/` 下通过 `python -m` 运行。

### 3.1 前向加噪可视化自检与模型参数量校验
```bash
python -m assets.check_forward
```
输出前向加噪各时间步统计表、`outputs/forward_process.png`，并校验 `MiniUNet` 输出形状与参数量（`4,131,201` / `4.131M`）。

### 3.2 训练模型
```bash
# 本地 CPU 快速冒烟验证（80 步，约 1 分钟）
python -m train.train --epochs 1 --max-steps 80 --batch-size 64 --lr 2e-4 \
  --save-path model/ddpm_mnist_smoke.pt --out-dir outputs/smoke

# GPU 正式训练（30 epochs / 14,040 步，RTX 3080 Ti 约 7.7 分钟）
python -m train.train --epochs 30 --batch-size 128 --lr 2e-4 --num-workers 4
```

### 3.3 固定初始噪声的多步数采样对比
```bash
# 一键对比 DDPM(1000/200/50) 与 DDIM(200/50)，固定 batch_size=64（8×8 网格）
python -m assets.eval_sample --checkpoint model/ddpm_mnist.pt --mode compare --num-samples 64

# 也可运行单次采样（例如 50 步 DDPM）
python -m assets.eval_sample --checkpoint model/ddpm_mnist.pt --mode single --sampler ddpm --steps 50 --num-samples 64
```

---

## 4. 核心实验结果速览

- **模型规模**：`4,131,201` 参数（`4.131M ≤ 5M`）
- **正式训练**：NVIDIA RTX 3080 Ti (12GB)，`30 epochs` / `14,040 steps`，耗时 `463.21 s`，MSE Loss 由 `1.1343` 收敛至 `0.0196`

| 采样器 | 步数 | Batch Size | 总耗时 (s) | 单张耗时 (ms) | 相对提速 | 原始像素范围 |
|---|---:|---:|---:|---:|---:|---|
| DDPM | 1000 | 64 | 5.90 | 92.1 | 1.00× | `[-1.04, 1.05]` |
| DDPM | 200 | 64 | 1.10 | 17.2 | 5.36× | `[-1.04, 1.04]` |
| DDPM | 50 | 64 | 0.27 | 4.3 | 21.52× | `[-1.04, 1.03]` |
| DDIM ($\eta=0$) | 200 | 64 | 1.15 | 18.0 | 5.11× | `[-1.00, 1.00]` |
| DDIM ($\eta=0$) | 50 | 64 | 0.28 | 4.3 | 21.37× | `[-1.00, 1.00]` |

**1000 步 DDPM 生成的 8×8 未筛选手写数字样本：**

![8x8 未筛选样本网格](outputs/samples_ddpm_1000.png)

---

## 参考资料
- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models* (DDPM). [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Song, J., Meng, C., & Ermon, S. (2020). *Denoising Diffusion Implicit Models* (DDIM). [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)

