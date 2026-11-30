import copy
from typing import Any, Dict

import torch
import torch.nn as nn


class EMA:
    """
    模型权重指数移动平均（Exponential Moving Average）。
    在每个 optimizer step 后调用 update(model)，维护平滑后的 shadow 权重以提升 DDPM/DDIM 采样稳定性。
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        warmup: bool = True,
    ):
        self.decay = decay
        self.warmup = warmup
        self.num_updates = 0

        self.ema_model = copy.deepcopy(model).eval()
        for param in self.ema_model.parameters():
            param.requires_grad_(False)

    def current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        """用当前训练模型参数更新 EMA 权重，返回本次实际使用的衰减率。"""
        self.num_updates += 1
        d = self.current_decay()

        for ema_param, param in zip(self.ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(d).add_(param.data, alpha=1.0 - d)

        for ema_buf, buf in zip(self.ema_model.buffers(), model.buffers()):
            ema_buf.copy_(buf)

        return d

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "ema_model": self.ema_model.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = state["decay"]
        self.warmup = state["warmup"]
        self.num_updates = state["num_updates"]
        self.ema_model.load_state_dict(state["ema_model"])

