import torch
import torch.nn as nn


def modulate(x, shift, scale):
    """AdaLN modulation function"""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNBlock(nn.Module):
    """
    Adaptive Layer Normalization with Zero-initialized gate.
    Used to inject global weather condition into spatial features.
    """

    def __init__(self, hidden_size, condition_dim, num_modulation_params=3):
        """
        Args:
            hidden_size: Feature dimension (C)
            condition_dim: Weather vector dimension (default 64)
            num_modulation_params: 3 for (shift, scale, gate)
        """
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        # Project weather vector to modulation parameters
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(condition_dim, num_modulation_params * hidden_size, bias=True),
        )

        # Zero-initialize the last linear layer for stability
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x, condition):
        """
        Args:
            x: Spatial features (B, H*W, C) or (B, C, H, W)
            condition: Weather vector (B, condition_dim)
        Returns:
            Modulated features (same shape as x)
        """
        # Handle both (B, C, H, W) and (B, H*W, C) formats
        input_format = x.shape
        if x.dim() == 4:  # (B, C, H, W)
            B, C, H, W = x.shape
            x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        else:  # (B, H*W, C)
            B, HW, C = x.shape

        # Generate modulation parameters
        shift, scale, gate = self.adaLN_modulation(condition).chunk(3, dim=1)

        # Apply adaptive layer norm
        x_normed = self.norm(x)
        x_modulated = modulate(x_normed, shift, scale)

        # Apply gating (zero-initialized, gradually learns)
        x = x + gate.unsqueeze(1) * x_modulated

        # Restore original shape
        if len(input_format) == 4:
            x = x.transpose(1, 2).reshape(B, C, H, W)

        return x
