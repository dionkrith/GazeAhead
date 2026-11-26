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
    """Standard pre-norm transformer block, applied over the temporal axis only (paper Eq. for the
    L_T temporal transformer blocks in Section 3.3)."""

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
    """One stage of the spatial decoder: 2x bilinear upsample -> conv -> GroupNorm -> GELU -> conv
    -> GroupNorm, with a residual add around the second conv/norm, then a final GELU."""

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
    """The shared decoder D (paper Section 3.4): four learned 2x upsampling stages (16x32 -> 32x64
    -> 64x128 -> 128x256 -> 256x512) via UpsampleRefineBlock, reaching img_size directly -- no
    resize applied outside the decoder."""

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
    """Temporal self-attention over the Tp observed feature maps produces a single context summary;
    a ConvLSTM is then unrolled for num_future_steps steps to produce one latent state per future
    horizon, decoded into a heatmap by a single shared spatial decoder (paper Sections 3.3-3.4).

    future_rollout_mode:
      'repeat': the context summary is re-fed unchanged at every future step; only the ConvLSTM's
          own hidden/cell state evolves (h_1 = ConvLSTM(summary, h_0, c_0),
          h_2 = ConvLSTM(summary, h_1, c_1), ...).
      'residual' (paper's recurrent future gaze forecasting, Section 3.4): the latent state itself
          evolves instead -- state_0 = context_summary,
          (h_k, c_k) = ConvLSTM(state_{k-1}, h_{k-1}, c_{k-1}),
          state_k = state_{k-1} + sigmoid(gate_logits_k) * residual_update_conv(h_k),
          decoded as D(state_k) instead of D(h_k). gate_logits_k is a learned per-step scalar passed
          through sigmoid to keep each step's update bounded in (0, 1) (the paper's alpha_k).

    multi_depth_layers (default None): when the encoder is built with matching out_layers, this
    decoder's input is (B, Tp, L, in_channels, Hp, Wp) -- an extra "level" axis of L tapped encoder
    blocks, concatenated on the channel axis before the first projection -- instead of the default
    (B, Tp, in_channels, Hp, Wp).

    Returns (B, num_future_steps, 1, Hp*8, Wp*8) at img_size directly (SpatialGazeDecoder reaches
    full resolution on its own; no external resize is applied by the caller)."""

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
        self.fuse_proj = nn.Sequential(
            nn.Conv2d(proj_in_channels, hidden_channels, kernel_size=1),
            nn.GroupNorm(min(32, hidden_channels), hidden_channels),
            nn.GELU(),
        )
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, max_T, hidden_channels))
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)
        self.temporal_blocks = nn.ModuleList([
            TemporalSelfAttentionBlock(hidden_channels, num_heads, dropout=dropout) for _ in range(num_attn_layers)
        ])

        self.future_convlstm = ConvLSTMCell(hidden_channels, hidden_channels, kernel_size=convlstm_kernel_size)

        if self.future_rollout_mode == 'residual':
            self.residual_update_conv = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
            self.gate_logits = nn.Parameter(torch.zeros(num_future_steps))

        self.spatial_decoder = SpatialGazeDecoder(hidden_channels)

    def forward(self, tokens_seq):
        """tokens_seq: (B, Tp, in_channels, Hp, Wp) if multi_depth_layers is None, else
        (B, Tp, L, in_channels, Hp, Wp) with L == len(multi_depth_layers).
        Returns (B, num_future_steps, 1, Hp*8, Wp*8)."""
        if self.multi_depth_layers:
            B, Tp, L, C, Hp, Wp = tokens_seq.shape
            tokens_seq = tokens_seq.reshape(B, Tp, L * C, Hp, Wp)   # concat levels on the channel axis
        else:
            B, Tp, C, Hp, Wp = tokens_seq.shape

        fused_frames = [self.fuse_proj(tokens_seq[:, t]) for t in range(Tp)]
        x = torch.stack(fused_frames, dim=1)   # (B, Tp, hidden, Hp, Wp)
        _, T, Ch, H, W = x.shape

        assert T <= self.temporal_pos_embed.shape[1], (
            f"sequence length {T} exceeds max_T={self.temporal_pos_embed.shape[1]} the head was built with"
        )

        x = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, Ch)
        x = x + self.temporal_pos_embed[:, :T]
        for block in self.temporal_blocks:
            x = block(x)

        context_summary = x[:, -1].reshape(B, H, W, Ch).permute(0, 3, 1, 2)   # (B, hidden, H, W) -- last step

        h, c = self.future_convlstm.init_hidden(B, (H, W), context_summary.device, context_summary.dtype)
        heatmaps = []
        if self.future_rollout_mode == 'repeat':
            for _ in range(self.num_future_steps):
                # context_summary re-fed every step; only (h, c) evolves
                h, c = self.future_convlstm(context_summary, h, c)
                heatmaps.append(self.spatial_decoder(h))
        else:   # 'residual' -- the latent state evolves; the ConvLSTM is fed the PREVIOUS state
            latent_state = context_summary
            for k in range(self.num_future_steps):
                h, c = self.future_convlstm(latent_state, h, c)
                residual_update = self.residual_update_conv(h)
                gate_k = torch.sigmoid(self.gate_logits[k])
                latent_state = latent_state + gate_k * residual_update
                heatmaps.append(self.spatial_decoder(latent_state))
        return torch.stack(heatmaps, dim=1)   # (B, num_future_steps, 1, Hp*8, Wp*8)
