
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 32,
        alpha: float = 32.0,
        scale: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        if rank <= 0:
            raise ValueError("rank must be positive")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        if not isinstance(base_layer, nn.Linear):
            raise TypeError("base_layer must be an nn.Linear")

        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.scale = scale

        # Freeze the pretrained parameters
        self.base_layer.requires_grad_(False)

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        # LoRA trainable parameters
        self.A = nn.Parameter(
            torch.empty(
                rank,
                in_features,
                device=base_layer.weight.device,
                dtype=torch.float32,
            )
        )

        self.B = nn.Parameter(
            torch.zeros(
                out_features,
                rank,
                device=base_layer.weight.device,
                dtype=torch.float32,
            )
        )

        # Initialize A using Kaiming initialization
        nn.init.kaiming_uniform_(self.A, a=5**0.5)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Original pre-trained layer path
        original_output = self.base_layer(x)

        # Low-rank adaptation path
        lora_input = self.dropout(x).to(self.A.dtype)
        lora_output = (lora_input @ self.A.T) @ self.B.T

        return original_output + self.scale * self.scaling * lora_output.to(original_output.dtype)
