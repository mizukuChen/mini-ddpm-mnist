import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

from assets.eval_sample import load_model_and_diffusion


def build_inception_feature_extractor(device: torch.device) -> nn.Module:
    """加载 ImageNet 预训练 Inception-v3 并去掉分类头，输出 2048 维 pool3 特征。"""
    weights = models.Inception_V3_Weights.DEFAULT
    net = models.inception_v3(weights=weights, aux_logits=True)
    net.fc = nn.Identity()
    net.eval().to(device)
    return net


@torch.no_grad()
def extract_inception_features(
    images: torch.Tensor,
    inception: nn.Module,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """
    输入 images: 形状 (N, 1, 28, 28)，像素范围 [-1, 1]。
    转为 3 通道 299x299 并按 ImageNet 标准化后提取 2048 维特征。
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    feats = []
    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size].to(device)
        # [-1, 1] -> [0, 1] -> 3 通道 -> 299x299 -> ImageNet 标准化
        batch = (batch.clamp(-1.0, 1.0) + 1.0) / 2.0
        batch = batch.repeat(1, 3, 1, 1)
        batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
        batch = (batch - mean) / std
        out = inception(batch)
        if hasattr(out, "logits"):
            out = out.logits
        feats.append(out.cpu().numpy())

    return np.concatenate(feats, axis=0)


def compute_frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """标准 FID 公式：||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2))。"""
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(fid, 0.0)


def get_feature_stats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(feats, axis=0)
    sigma = np.cov(feats, rowvar=False)
    return mu, sigma


def load_real_mnist(num_samples: int, seed: int) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=256, shuffle=True, generator=gen)
    chunks = []
    collected = 0
    for imgs, _ in loader:
        chunks.append(imgs)
        collected += imgs.shape[0]
        if collected >= num_samples:
            break
    return torch.cat(chunks, dim=0)[:num_samples]


@torch.no_grad()
def generate_batches(
    model,
    diffusion,
    sampler_name: str,
    steps: int,
    x_T_all: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    outputs = []
    start = time.perf_counter()
    for i in tqdm(
        range(0, x_T_all.shape[0], batch_size),
        desc=f"Gen {sampler_name}-{steps} for FID",
    ):
        x_T = x_T_all[i : i + batch_size]
        shape = tuple(x_T.shape)
        if sampler_name == "DDPM":
            imgs = diffusion.sample_ddpm(
                model,
                shape=shape,
                device=device,
                num_steps=steps,
                x_T=x_T,
                show_progress=False,
            )
        else:
            imgs = diffusion.sample_ddim(
                model,
                shape=shape,
                device=device,
                num_steps=steps,
                eta=0.0,
                x_T=x_T,
                show_progress=False,
            )
        outputs.append(imgs.cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return torch.cat(outputs, dim=0), elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute FID across DDPM/DDIM step counts (recommended on GPU)"
    )
    parser.add_argument("--checkpoint", type=str, default="model/ddpm_mnist.pt")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="用于 FID 的样本总数（建议 GPU 上 >= 1000）",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="采样与特征提取批大小")
    parser.add_argument("--seed", type=int, default=42, help="固定初始噪声种子")
    parser.add_argument("--out-dir", type=str, default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"FID 评估设备: {device} | 样本总数: {args.num_samples} | batch_size: {args.batch_size}")

    model, diffusion, _ = load_model_and_diffusion(args.checkpoint, device)
    inception = build_inception_feature_extractor(device)

    print("提取真实 MNIST 测试集特征...")
    real_imgs = load_real_mnist(args.num_samples, seed=args.seed)
    real_feats = extract_inception_features(real_imgs, inception, device, args.batch_size)
    mu_real, sigma_real = get_feature_stats(real_feats)

    # 固定同一批初始噪声
    torch.manual_seed(args.seed)
    x_T_all = torch.randn(args.num_samples, 1, 28, 28)

    configs = [
        ("DDPM", 1000),
        ("DDPM", 200),
        ("DDPM", 50),
        ("DDIM", 200),
        ("DDIM", 50),
    ]

    rows = []
    for idx, (sampler_name, steps) in enumerate(configs):
        torch.manual_seed(args.seed + 2000 + idx)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + 2000 + idx)

        gen_imgs, gen_sec = generate_batches(
            model, diffusion, sampler_name, steps, x_T_all, args.batch_size, device
        )
        gen_feats = extract_inception_features(gen_imgs, inception, device, args.batch_size)
        mu_gen, sigma_gen = get_feature_stats(gen_feats)
        fid = compute_frechet_distance(mu_real, sigma_real, mu_gen, sigma_gen)

        rows.append(
            {
                "sampler": sampler_name,
                "steps": steps,
                "num_samples": args.num_samples,
                "gen_sec": gen_sec,
                "fid": fid,
            }
        )
        print(f"[{sampler_name}-{steps}] FID = {fid:.2f} | 采样耗时 = {gen_sec:.2f}s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "fid_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sampler", "steps", "num_samples", "gen_sec", "fid"])
        for r in rows:
            writer.writerow(
                [r["sampler"], r["steps"], r["num_samples"], f"{r['gen_sec']:.2f}", f"{r['fid']:.2f}"]
            )

    md_lines = [
        "| Sampler | Steps | Num Samples | Gen Time (s) | FID (↓) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['sampler']} | {r['steps']} | {r['num_samples']} | {r['gen_sec']:.2f} | {r['fid']:.2f} |"
        )
    md_text = "\n".join(md_lines)
    md_path = out_dir / "fid_summary.md"
    md_path.write_text(md_text + "\n", encoding="utf-8")

    print("\n=== FID 评估汇总 ===")
    print(md_text)
    print(f"\n结果已保存至: {csv_path} 与 {md_path}")


if __name__ == "__main__":
    main()

