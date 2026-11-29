from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms

from core.diffusion import GaussianDiffusion
from core.unet import MiniUNet, count_parameters


def to_display_range(x: torch.Tensor) -> torch.Tensor:
    """将 [-1, 1] 图像先截断到 [-1, 1]，再线性反映射回 [0, 1] 用于显示。"""
    return (x.clamp(-1.0, 1.0) + 1.0) / 2.0


def pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    """计算两张图展平后的皮尔逊相关系数。"""
    a_flat = a.flatten().float()
    b_flat = b.flatten().float()
    a_centered = a_flat - a_flat.mean()
    b_centered = b_flat - b_flat.mean()
    denom = a_centered.norm() * b_centered.norm()
    if denom.item() == 0.0:
        return 0.0
    return (torch.dot(a_centered, b_centered) / denom).item()


def main():
    torch.manual_seed(42)

    # 1. 加载 MNIST 并线性归一化到 [-1, 1]
    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # [0, 255] -> [0, 1]
            transforms.Normalize((0.5,), (0.5,)),  # [0, 1] -> [-1, 1]
        ]
    )
    dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    x_0, label = dataset[0]  # 形状 (1, 28, 28)
    x_0_batch = x_0.unsqueeze(0)  # 形状 (1, 1, 28, 28)

    print(
        f"Sample index=0, label={label}, shape={tuple(x_0.shape)}, "
        f"min={x_0.min().item():.3f}, max={x_0.max().item():.3f}"
    )

    # 2. 初始化 T=1000 线性噪声调度扩散过程
    diffusion = GaussianDiffusion(timesteps=1000, beta_start=1e-4, beta_end=0.02)

    # 3. 展示数学时间步 t = 0, 100, 200, ..., 1000
    display_steps = list(range(0, 1001, 100))
    # 固定同一份标准高斯噪声，更直观地观察同一噪声随 t 逐渐淹没原图的过程
    fixed_noise = torch.randn_like(x_0_batch)

    images = []
    print("\n" + f"{'t':>5} | {'alpha_bar':>10} | {'mean(x_t)':>10} | {'std(x_t)':>10} | {'corr(x_t,x_0)':>14}")
    print("-" * 60)

    for step in display_steps:
        if step == 0:
            x_t = x_0_batch
            alpha_bar = 1.0
        else:
            t_idx = torch.tensor([step - 1], dtype=torch.long)
            x_t = diffusion.q_sample(x_0_batch, t_idx, noise=fixed_noise)
            alpha_bar = diffusion.alphas_cumprod[step - 1].item()

        mean_val = x_t.mean().item()
        std_val = x_t.std().item()
        corr_val = pearson_corr(x_t, x_0_batch)
        print(
            f"{step:5d} | {alpha_bar:10.6f} | {mean_val:10.4f} | {std_val:10.4f} | {corr_val:14.4f}"
        )
        images.append((step, to_display_range(x_t[0, 0]).numpy()))

    # 4. 绘制 1x11 加噪过程图并保存
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "forward_process.png"

    fig, axes = plt.subplots(1, len(images), figsize=(16, 2.2))
    for ax, (step, img) in zip(axes, images):
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"t={step}", fontsize=10)
        ax.axis("off")

    fig.suptitle(f"DDPM Forward Process (Linear Schedule, MNIST label={label})", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n已保存前向加噪可视化图像至: {out_path}")

    # 5. 自检 MiniUNet：参数量统计与输入/输出形状验证
    model = MiniUNet(in_channels=1, out_channels=1, base_channels=64, time_dim=256)
    num_params = count_parameters(model)
    dummy_x = torch.randn(4, 1, 28, 28)
    dummy_t = torch.randint(0, 1000, (4,))
    with torch.no_grad():
        pred_noise = model(dummy_x, dummy_t)

    print("\n=== MiniUNet 自检 ===")
    print(f"可训练参数量: {num_params:,} ({num_params / 1e6:.3f}M) | 要求 <= 5.000M")
    assert num_params <= 5_000_000, f"参数量超标: {num_params}"
    print(f"输入 x_t 形状: {tuple(dummy_x.shape)}, t 形状: {tuple(dummy_t.shape)}")
    print(f"输出 pred_noise 形状: {tuple(pred_noise.shape)}")
    assert pred_noise.shape == dummy_x.shape, "输出形状与输入不一致！"
    print("MiniUNet 形状与参数量检查全部通过！")


if __name__ == "__main__":
    main()

