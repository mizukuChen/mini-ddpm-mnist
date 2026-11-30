import argparse
import csv
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid, save_image

from core.diffusion import GaussianDiffusion
from core.unet import MiniUNet


def load_model_and_diffusion(
    checkpoint_path: str,
    device: torch.device,
    use_ema: bool = True,
):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]

    model = MiniUNet(
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        base_channels=cfg["base_channels"],
        time_dim=cfg["time_dim"],
    ).to(device)

    if use_ema and "ema_state_dict" in ckpt:
        model.load_state_dict(ckpt["ema_state_dict"]["ema_model"])
        print("已加载 EMA 权重进行采样")
    else:
        model.load_state_dict(ckpt["model_state_dict"])
        print("已加载原始训练权重进行采样")
    model.eval()

    diffusion = GaussianDiffusion(
        timesteps=cfg["timesteps"],
        beta_start=cfg["beta_start"],
        beta_end=cfg["beta_end"],
    ).to(device)

    return model, diffusion, ckpt


def to_display_range(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1.0, 1.0) + 1.0) / 2.0


def save_comparison_figure(
    results: list[dict],
    out_path: Path,
    max_show: int = 8,
) -> None:
    """
    将不同采样器/步数在“完全相同初始噪声 x_T”下生成的前 max_show 张样本
    按行对齐拼成横向对比图，便于直接放入实验报告。
    """
    n_rows = len(results)
    n_cols = min(max_show, results[0]["samples"].shape[0])

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(n_cols * 1.35 + 1.6, n_rows * 1.45)
    )
    if n_rows == 1:
        axes = [axes]

    for row_idx, item in enumerate(results):
        imgs = to_display_range(item["samples"][:n_cols, 0]).cpu().numpy()
        row_axes = axes[row_idx] if n_cols > 1 else [axes[row_idx]]
        for col_idx in range(n_cols):
            ax = row_axes[col_idx]
            ax.imshow(imgs[col_idx], cmap="gray", vmin=0.0, vmax=1.0)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(f"Noise #{col_idx + 1}", fontsize=9)
        # 在每行左侧标注采样器、步数和耗时
        row_axes[0].text(
            -0.12,
            0.5,
            f"{item['sampler']}\n{item['steps']} steps\n({item['elapsed_sec']:.2f}s)",
            transform=row_axes[0].transAxes,
            va="center",
            ha="right",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "Fixed Initial Noise Comparison Across Samplers & Step Counts",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate & compare DDPM / DDIM sampling across step counts"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="model/ddpm_mnist.pt",
        help="训练好的模型权重路径",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=64,
        help="固定 batch size（正式实验默认 64 -> 8x8 网格；本地 CPU 快速测试可设为 4）",
    )
    parser.add_argument("--seed", type=int, default=42, help="固定初始噪声 x_T 随机种子")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["compare", "single"],
        default="compare",
        help="compare: 对比 DDPM(1000/200/50) 与 DDIM(200/50); single: 仅运行单次采样",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        choices=["ddpm", "ddim"],
        default="ddpm",
        help="single 模式下的采样器",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="single 模式下的采样步数",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs",
        help="输出目录（保存样本网格、对比图与评估表）",
    )
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="强制使用原始权重而非 EMA 权重采样",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"采样设备: {device} | 加载权重: {args.checkpoint} | batch_size={args.num_samples}")

    model, diffusion, _ = load_model_and_diffusion(
        args.checkpoint, device, use_ema=not args.no_ema
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 严格固定初始噪声批次 x_T
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    shape = (args.num_samples, 1, 28, 28)
    x_T = torch.randn(shape, device=device)

    # 2. 确定要评估的 (sampler, steps) 配置列表
    if args.mode == "single":
        configs = [(args.sampler.upper(), args.steps)]
    else:
        configs = [
            ("DDPM", 1000),
            ("DDPM", 200),
            ("DDPM", 50),
            ("DDIM", 200),
            ("DDIM", 50),
        ]

    nrow = int(math.isqrt(args.num_samples))
    if nrow * nrow != args.num_samples:
        nrow = math.ceil(math.sqrt(args.num_samples))

    results = []
    baseline_time = None

    for idx, (sampler_name, steps) in enumerate(configs):
        # 每次运行独立固定过程随机种子，防止采样器间随机数状态漂移
        torch.manual_seed(args.seed + 1000 + idx)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + 1000 + idx)

        start = time.perf_counter()
        if sampler_name == "DDPM":
            samples = diffusion.sample_ddpm(
                model, shape=shape, device=device, num_steps=steps, x_T=x_T
            )
        else:
            samples = diffusion.sample_ddim(
                model, shape=shape, device=device, num_steps=steps, eta=0.0, x_T=x_T
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        if baseline_time is None:
            baseline_time = elapsed
        speedup = baseline_time / max(elapsed, 1e-8)

        oob_ratio = ((samples < -1.0) | (samples > 1.0)).float().mean().item() * 100.0
        grid_path = out_dir / f"samples_{sampler_name.lower()}_{steps}.png"
        save_image(to_display_range(samples), grid_path, nrow=nrow, padding=2)

        results.append(
            {
                "sampler": sampler_name,
                "steps": steps,
                "batch_size": args.num_samples,
                "elapsed_sec": elapsed,
                "ms_per_img": (elapsed / args.num_samples) * 1000.0,
                "speedup": speedup,
                "min_val": samples.min().item(),
                "max_val": samples.max().item(),
                "oob_pct": oob_ratio,
                "grid_path": str(grid_path),
                "samples": samples.cpu(),
            }
        )

    # 3. 保存横向对比图与评估汇总表 (CSV + Markdown)
    if len(results) > 1:
        comp_path = out_dir / "comparison_steps.png"
        save_comparison_figure(results, comp_path, max_show=min(8, args.num_samples))

    csv_path = out_dir / "eval_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sampler",
                "steps",
                "batch_size",
                "elapsed_sec",
                "ms_per_img",
                "speedup",
                "min_val",
                "max_val",
                "oob_pct",
                "grid_path",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r["sampler"],
                    r["steps"],
                    r["batch_size"],
                    f"{r['elapsed_sec']:.3f}",
                    f"{r['ms_per_img']:.2f}",
                    f"{r['speedup']:.2f}x",
                    f"{r['min_val']:.3f}",
                    f"{r['max_val']:.3f}",
                    f"{r['oob_pct']:.2f}%",
                    r["grid_path"],
                ]
            )

    md_lines = [
        "| Sampler | Steps | Batch Size | Total Time (s) | Time / Image (ms) | Speedup | Raw Range | OOB (>1 / <-1) |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['sampler']} | {r['steps']} | {r['batch_size']} | "
            f"{r['elapsed_sec']:.2f} | {r['ms_per_img']:.1f} | {r['speedup']:.2f}x | "
            f"[{r['min_val']:.2f}, {r['max_val']:.2f}] | {r['oob_pct']:.2f}% |"
        )
    md_text = "\n".join(md_lines)
    md_path = out_dir / "eval_summary.md"
    md_path.write_text(md_text + "\n", encoding="utf-8")

    print("\n=== 采样对比汇总表 ===")
    print(md_text)
    print(f"\n汇总表已保存至: {csv_path} 与 {md_path}")
    if len(results) > 1:
        print(f"横向同噪声对比图已保存至: {out_dir / 'comparison_steps.png'}")


if __name__ == "__main__":
    main()
