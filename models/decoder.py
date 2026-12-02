"""GazeAhead's decoder: temporal self-attention + ConvLSTM future rollout + shared spatial decoder."""
import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_dim = hidden_dim
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim,
                               kernel_size=kernel_size, padding=padding)

    def forward(self, x, h_prev, c_prev):
        combined = torch.cat([x, h_prev], dim=1)
        cc_i, cc_f, cc_o, cc_g = torch.split(self.conv(combined), self.hidden_dim, dim=1)
        i, f, o = torch.sigmoid(cc_i), torch.sigmoid(cc_f), torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size, spatial_size, device, dtype):
        h, w = spatial_size
        return (torch.zeros(batch_size, self.hidden_dim, h, w, device=device, dtype=dtype),
                torch.zeros(batch_size, self.hidden_dim, h, w, device=device, dtype=dtype))


class TemporalSelfAttentionBlock(nn.Module):
    """Post-norm transformer block applied over the temporal axis."""

    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        # x: (N, T, C) -- N = B*H*W, independent sequences, no masking needed
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.mlp(x))
        return x


class UpsampleRefineBlock(nn.Module):
    """Decoder stage: 2x bilinear upsample, conv-norm-GELU, then conv-norm with a residual add and GELU."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(min(16, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(16, c_out), c_out)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.up(x)
        x = self.act(self.norm1(self.conv1(x)))
        residual = x
        x = self.norm2(self.conv2(x))
        x = self.act(x + residual)
        return x


class SpatialGazeDecoder(nn.Module):
    """Shared decoder: four 2x upsampling stages (16x upsampling in total) and a 1x1 prediction conv."""

    def __init__(self, in_channels=128):
        super().__init__()
        self.up1 = UpsampleRefineBlock(in_channels, in_channels)
        self.up2 = UpsampleRefineBlock(in_channels, in_channels // 2)
        self.up3 = UpsampleRefineBlock(in_channels // 2, in_channels // 4)
        self.up4 = UpsampleRefineBlock(in_channels // 4, in_channels // 8)
        self.pred = nn.Conv2d(in_channels // 8, 1, kernel_size=1)

    def forward(self, x):
        x = self.up1(x)   # 16x32 -> 32x64
        x = self.up2(x)   # -> 64x128
        x = self.up3(x)   # -> 128x256
        x = self.up4(x)   # -> 256x512
        return self.pred(x)


class RecurrentGazeForecaster(nn.Module):
    """Temporal self-attention over the observed feature maps, then a ConvLSTM rollout whose
    states are decoded into one heatmap per future step by a shared spatial decoder.

    Args:
        multi_depth_layers: tapped encoder blocks; the input then has an extra level axis,
            (B, Tp, L, in_channels, Hp, Wp), concatenated on the channel axis.
        future_rollout_mode: 'repeat' feeds the context summary at every step; 'residual' evolves
            the latent state, state_k = state_{k-1} + sigmoid(alpha_k) * delta_proj(h_k).
    """

    def __init__(self, in_channels, hidden_channels=128, num_attn_layers=2, num_heads=4, max_T=32,
                 dropout=0.1, num_future_steps=3, convlstm_kernel_size=3,
                 multi_depth_layers=None, future_rollout_mode='repeat'):
        super().__init__()
        self.num_future_steps = num_future_steps
        self.multi_depth_layers = list(multi_depth_layers) if multi_depth_layers else None
        if future_rollout_mode not in ('repeat', 'residual'):
            raise ValueError(f"Unknown future_rollout_mode: {future_rollout_mode!r} (expected 'repeat' or 'residual')")
        self.future_rollout_mode = future_rollout_mode

        proj_in_channels = in_channels * len(self.multi_depth_layers) if self.multi_depth_layers else in_channels
        self.proj = nn.Sequential(
            nn.Conv2d(proj_in_channels, hidden_channels, kernel_size=1),
            nn.GroupNorm(min(32, hidden_channels), hidden_channels),
            nn.GELU(),
        )
        self.temporal_pos = nn.Parameter(torch.zeros(1, max_T, hidden_channels))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        self.temporal_blocks = nn.ModuleList([
            TemporalSelfAttentionBlock(hidden_channels, num_heads, dropout=dropout) for _ in range(num_attn_layers)
        ])

        self.future_convlstm = ConvLSTMCell(hidden_channels, hidden_channels, kernel_size=convlstm_kernel_size)

        if self.future_rollout_mode == 'residual':
            self.delta_proj = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
            self.alpha_raw = nn.Parameter(torch.zeros(num_future_steps))

        self.output_conv = SpatialGazeDecoder(hidden_channels)

    def forward(self, tokens_seq):
        """tokens_seq: (B, Tp, [L,] in_channels, Hp, Wp). Returns (B, num_future_steps, 1, 16*Hp, 16*Wp)."""
        if self.multi_depth_layers:
            B, Tp, L, C, Hp, Wp = tokens_seq.shape
            tokens_seq = tokens_seq.reshape(B, Tp, L * C, Hp, Wp)   # concat levels on the channel axis
        else:
            B, Tp, C, Hp, Wp = tokens_seq.shape

        fused_frames = [self.proj(tokens_seq[:, t]) for t in range(Tp)]
        x = torch.stack(fused_frames, dim=1)   # (B, Tp, hidden, Hp, Wp)
        _, T, Ch, H, W = x.shape

        assert T <= self.temporal_pos.shape[1], (
            f"sequence length {T} exceeds max_T={self.temporal_pos.shape[1]} the head was built with"
        )

        x = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, Ch)
        x = x + self.temporal_pos[:, :T]
        for block in self.temporal_blocks:
            x = block(x)

        context_summary = x[:, -1].reshape(B, H, W, Ch).permute(0, 3, 1, 2)   # (B, hidden, H, W) -- last step

        h, c = self.future_convlstm.init_hidden(B, (H, W), context_summary.device, context_summary.dtype)
        heatmaps = []
        if self.future_rollout_mode == 'repeat':
            for _ in range(self.num_future_steps):
                # context_summary re-fed every step; only (h, c) evolves
                h, c = self.future_convlstm(context_summary, h, c)
                heatmaps.append(self.output_conv(h))
        else:   # 'residual' -- the latent state evolves; the ConvLSTM is fed the PREVIOUS state
            latent_state = context_summary
            for k in range(self.num_future_steps):
                h, c = self.future_convlstm(latent_state, h, c)
                residual_update = self.delta_proj(h)
                gate_k = torch.sigmoid(self.alpha_raw[k])
                latent_state = latent_state + gate_k * residual_update
                heatmaps.append(self.output_conv(latent_state))
        return torch.stack(heatmaps, dim=1)   # (B, num_future_steps, 1, 16*Hp, 16*Wp)
