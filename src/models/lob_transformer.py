import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class Time2Vec(nn.Module):
    """
    Learnable continuous-time positional encoding:
      - 1 linear term: w0 * tau + b0
      - (d_model - 1) sinusoidal terms: sin(w_i * tau + b_i)
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.w_linear = nn.Parameter(torch.randn(1, 1, 1) * 0.02)
        self.b_linear = nn.Parameter(torch.zeros(1, 1, 1))
        self.w_periodic = nn.Parameter(torch.randn(1, 1, d_model - 1) * 0.02)
        self.b_periodic = nn.Parameter(torch.zeros(1, 1, d_model - 1))

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tau: Continuous inter-arrival time tensor of shape (B, T, 1).
        Returns:
            Tensor of shape (B, T, d_model).
        """
        v_lin = self.w_linear * tau + self.b_linear
        v_sin = torch.sin(self.w_periodic * tau + self.b_periodic)
        return torch.cat([v_lin, v_sin], dim=-1)


class CausalSpatialStem(nn.Module):
    """
    1D depthwise + pointwise causal convolution stem over the 57-channel LOB sequence.
    Uses left-only padding (kernel_size - 1) so future ticks never leak into earlier positions.
    """

    def __init__(self, in_features: int, d_model: int, kernel_size: int = 3):
        super().__init__()
        self.causal_pad = kernel_size - 1
        self.depthwise = nn.Conv1d(
            in_channels=in_features,
            out_channels=in_features,
            kernel_size=kernel_size,
            groups=in_features,
            padding=0,
        )
        self.pointwise = nn.Conv1d(
            in_channels=in_features,
            out_channels=d_model,
            kernel_size=1,
        )
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input sequence of shape (B, T, in_features).
        Returns:
            Projected sequence of shape (B, T, d_model).
        """
        # (B, T, C) -> (B, C, T)
        h = x.transpose(1, 2)
        h = F.pad(h, (self.causal_pad, 0))
        h = self.depthwise(h)
        h = self.pointwise(h)
        # (B, d_model, T) -> (B, T, d_model)
        h = h.transpose(1, 2)
        h = self.act(h)
        return self.norm(h)


class CausalTransformerBlock(nn.Module):
    """
    Pre-LayerNorm causal Transformer encoder block using scaled_dot_product_attention.
    Supports optional attention weight extraction for telemetry visualization.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        dim_feedforward = 4 * d_model
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        h = self.norm1(x)

        qkv = self.qkv_proj(h).view(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, n_heads, T, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_weights: Optional[torch.Tensor] = None
        if return_attention:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal_mask = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)
            attn_dropped = F.dropout(
                attn_weights, p=self.dropout_p if self.training else 0.0
            )
            attn_out = torch.matmul(attn_dropped, v)
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.resid_drop(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))

        if return_attention:
            assert attn_weights is not None
            return x, attn_weights
        return x


class LOBTransformer(nn.Module):
    """
    Spatial-Temporal Continuous-Time Transformer for multi-horizon Limit Order Book forecasting.
    """

    LOG_DT_INDEX = 36

    def __init__(
        self,
        in_features: int = 57,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        seq_len: int = 100,
        num_horizons: int = 3,
        num_classes: int = 3,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.in_features = in_features
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.seq_len = seq_len
        self.num_horizons = num_horizons
        self.num_classes = num_classes

        self.spatial_stem = CausalSpatialStem(in_features=in_features, d_model=d_model, kernel_size=3)
        self.time2vec = Time2Vec(d_model=d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.emb_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(d_model=d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )

        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_horizons * num_classes)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: Input window tensor of shape (B, T, in_features).
            return_attention: If True, also returns last layer causal attention map (B, n_heads, T, T).
        Returns:
            logits of shape (B, num_horizons, num_classes), or (logits, attn_map) if return_attention=True.
        """
        B, T, _ = x.shape
        if T > self.seq_len:
            raise ValueError(f"Sequence length T={T} exceeds configured max seq_len={self.seq_len}.")

        log_dt = x[:, :, self.LOG_DT_INDEX : self.LOG_DT_INDEX + 1]
        token_emb = self.spatial_stem(x)
        time_emb = self.time2vec(log_dt)
        h = self.emb_drop(token_emb + time_emb + self.pos_emb[:, :T, :])

        last_attn: Optional[torch.Tensor] = None
        for idx, block in enumerate(self.blocks):
            is_last = idx == self.n_layers - 1
            if return_attention and is_last:
                h, last_attn = block(h, return_attention=True)
            else:
                h = block(h, return_attention=False)

        # Pool final causal token representation
        pooled = self.final_norm(h[:, -1, :])
        logits = self.head(pooled).view(B, self.num_horizons, self.num_classes)

        if return_attention:
            assert last_attn is not None
            return logits, last_attn
        return logits
