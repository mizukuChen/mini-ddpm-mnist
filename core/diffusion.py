import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
    """
    按时间步索引 t (B,) 从一维预计算张量 a (T,) 中取值，
    并 reshape 成 (B, 1, 1, ...) 以便与形状为 x_shape 的图像张量做逐样本广播相乘。
    """
    batch_size = t.shape[0]
    out = a.gather(0, t)
    return out.view(batch_size, *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion(nn.Module):
    """
    无条件 DDPM 扩散过程（线性噪声调度）。
    说明：
    - 代码内部时间步采用 0-indexed: t_idx in {0, 1, ..., T-1}
      对应数学公式中的 t in {1, 2, ..., T}（x_0 为原始图像）。
    - 继承 nn.Module 并使用 register_buffer 存储预计算系数，
      调用 .to(device) 时所有系数会自动迁移到 CPU/GPU。
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.timesteps = timesteps

        # 1. 线性噪声调度 beta_1 ~ beta_T
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        # 2. alpha_t = 1 - beta_t
        alphas = 1.0 - betas
        # 3. alpha_bar_t = prod_{s=1}^t alpha_s
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # 4. 一步加噪所需系数
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        # 5. 反向采样（Algorithm 2）所需预计算系数
        # alpha_bar_{t-1}，约定 alpha_bar_0 = 1.0
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        # 后验方差 beta_tilde_t = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

        # 注册为 buffer（非可训练参数，但随模块保存与切换设备）
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod
        )
        self.register_buffer("sqrt_recip_alphas", sqrt_recip_alphas)
        self.register_buffer("posterior_variance", posterior_variance)

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        前向过程一步采样 q(x_t | x_0):
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
        参数:
            x_0: 归一化到 [-1, 1] 的原图，形状 (B, C, H, W)
            t:   0-indexed 时间步，形状 (B,)，取值范围 [0, T-1]
            noise: 标准高斯噪声 eps ~ N(0, I)，若为 None 则现场采样
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha_bar_t = extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alpha_bar_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )
        return sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise

    def p_losses(
        self,
        model: nn.Module,
        x_0: torch.Tensor,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        DDPM Algorithm 1 训练损失：
            1) 随机采样 t ~ Uniform({0, ..., T-1})
            2) 随机采样 eps ~ N(0, I)，一步加噪得到 x_t
            3) 用网络预测噪声 eps_theta(x_t, t)
            4) 计算预测噪声与真实噪声的 MSE 损失
        """
        if t is None:
            t = torch.randint(0, self.timesteps, (x_0.shape[0],), device=x_0.device, dtype=torch.long)
        if noise is None:
            noise = torch.randn_like(x_0)

        x_t = self.q_sample(x_0, t, noise=noise)
        pred_noise = model(x_t, t)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        t_index: int,
    ) -> torch.Tensor:
        """
        DDPM Algorithm 2 单步反向采样：从 x_t 采样 x_{t-1}。
        """
        betas_t = extract(self.betas, t, x_t.shape)
        sqrt_one_minus_alpha_bar_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_t.shape
        )
        sqrt_recip_alpha_t = extract(self.sqrt_recip_alphas, t, x_t.shape)

        # 均值 mu_theta(x_t, t)
        pred_noise = model(x_t, t)
        model_mean = sqrt_recip_alpha_t * (
            x_t - (betas_t / sqrt_one_minus_alpha_bar_t) * pred_noise
        )

        # 最后一步 (t_index == 0，即回到 x_0) 不加随机噪声
        if t_index == 0:
            return model_mean

        posterior_var_t = extract(self.posterior_variance, t, x_t.shape)
        noise = torch.randn_like(x_t)
        return model_mean + torch.sqrt(posterior_var_t) * noise

    def _make_timestep_sequence(self, num_steps: int) -> list[int]:
        """从 [0, T-1] 中均匀选取 num_steps 个单调递增时间步（含 0 与 T-1）。"""
        assert 1 <= num_steps <= self.timesteps, (
            f"num_steps 必须在 [1, {self.timesteps}] 内，当前为 {num_steps}"
        )
        if num_steps == self.timesteps:
            return list(range(self.timesteps))
        seq = torch.linspace(0, self.timesteps - 1, num_steps).round().long().tolist()
        return seq

    @torch.no_grad()
    def sample_ddpm(
        self,
        model: nn.Module,
        shape: tuple[int, int, int, int],
        device: torch.device,
        num_steps: int | None = None,
        x_T: torch.Tensor | None = None,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """
        DDPM Ancestral Sampling（支持完整 T 步及重选时间点的少步采样）：
        当 num_steps < T 时，按保留时间点的累计 alpha_bar 重新计算相邻转移系数：
            alpha_eff = alpha_bar_curr / alpha_bar_prev
            beta_eff  = 1 - alpha_eff
            posterior_var = beta_eff * (1 - alpha_bar_prev) / (1 - alpha_bar_curr)
        当 num_steps == T 时，严格等价于原版 1000 步 DDPM。
        """
        if num_steps is None:
            num_steps = self.timesteps

        batch_size = shape[0]
        x = (
            x_T.clone().to(device)
            if x_T is not None
            else torch.randn(shape, device=device)
        )

        seq = self._make_timestep_sequence(num_steps)
        # 构造 (t_curr, t_prev) 配对，最后一步 t_prev = -1 表示 alpha_bar_prev = 1.0
        pairs = list(zip(reversed(seq), reversed([-1] + seq[:-1])))
        if show_progress:
            pairs = tqdm(pairs, total=len(pairs), desc=f"DDPM Sampling ({num_steps})")

        for t_curr, t_prev in pairs:
            t_tensor = torch.full((batch_size,), t_curr, device=device, dtype=torch.long)
            pred_noise = model(x, t_tensor)

            alpha_bar_curr = self.alphas_cumprod[t_curr]
            alpha_bar_prev = (
                self.alphas_cumprod[t_prev]
                if t_prev >= 0
                else torch.tensor(1.0, device=device, dtype=alpha_bar_curr.dtype)
            )

            alpha_eff = alpha_bar_curr / alpha_bar_prev
            beta_eff = 1.0 - alpha_eff

            model_mean = (1.0 / torch.sqrt(alpha_eff)) * (
                x - (beta_eff / torch.sqrt(1.0 - alpha_bar_curr)) * pred_noise
            )

            if t_prev < 0:
                x = model_mean
            else:
                posterior_var = (
                    beta_eff * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_curr)
                )
                x = model_mean + torch.sqrt(posterior_var) * torch.randn_like(x)

        return x

    @torch.no_grad()
    def sample_ddim(
        self,
        model: nn.Module,
        shape: tuple[int, int, int, int],
        device: torch.device,
        num_steps: int = 50,
        eta: float = 0.0,
        x_T: torch.Tensor | None = None,
        clip_x0: bool = True,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """
        DDIM 加速采样（Song et al., 2020）。
        默认 eta=0.0 为完全确定性采样：
            1) x0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t)
            2) x_{t_prev} = sqrt(alpha_bar_prev) * x0_hat
                            + sqrt(1 - alpha_bar_prev - sigma^2) * eps_theta
                            + sigma * z
        """
        batch_size = shape[0]
        x = (
            x_T.clone().to(device)
            if x_T is not None
            else torch.randn(shape, device=device)
        )

        seq = self._make_timestep_sequence(num_steps)
        pairs = list(zip(reversed(seq), reversed([-1] + seq[:-1])))
        if show_progress:
            pairs = tqdm(pairs, total=len(pairs), desc=f"DDIM Sampling ({num_steps})")

        for t_curr, t_prev in pairs:
            t_tensor = torch.full((batch_size,), t_curr, device=device, dtype=torch.long)
            pred_noise = model(x, t_tensor)

            alpha_bar_curr = self.alphas_cumprod[t_curr]
            alpha_bar_prev = (
                self.alphas_cumprod[t_prev]
                if t_prev >= 0
                else torch.tensor(1.0, device=device, dtype=alpha_bar_curr.dtype)
            )

            # 1. 反推当前估计的干净图 x0_hat
            pred_x0 = (
                x - torch.sqrt(1.0 - alpha_bar_curr) * pred_noise
            ) / torch.sqrt(alpha_bar_curr)
            if clip_x0:
                pred_x0 = pred_x0.clamp(-1.0, 1.0)

            if t_prev < 0:
                x = pred_x0
                continue

            # 2. DDIM 跳步更新（eta=0 时 sigma=0，无随机噪声）
            sigma = (
                eta
                * torch.sqrt(
                    (1.0 - alpha_bar_prev)
                    / (1.0 - alpha_bar_curr)
                    * (1.0 - alpha_bar_curr / alpha_bar_prev)
                )
            )
            dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0)) * pred_noise
            noise = torch.randn_like(x) if eta > 0.0 else 0.0
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * noise

        return x

