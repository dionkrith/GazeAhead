"""GazeAheadNetwork: pretrained V-JEPA2 encoder (optionally LoRA-adapted) feeding RecurrentGazeForecaster."""
import torch
import torch.nn as nn

from models.encoder import NUM_CONTEXT_FRAMES, init_vjepa2_import, load_encoder, apply_lora
from models.decoder import RecurrentGazeForecaster


class GazeAheadNetwork(nn.Module):
    """Frozen V-JEPA2 encoder (with optional LoRA adapters) followed by RecurrentGazeForecaster."""

    def __init__(self, vjepa2_dir, checkpoint_path, img_size,
                 num_context_frames=NUM_CONTEXT_FRAMES,
                 resolution=(256, 512), hidden_channels=128, freeze_encoder=True,
                 num_future_steps=3, convlstm_kernel_size=3,
                 temporal_attn_num_layers=2, temporal_attn_num_heads=4,
                 temporal_attn_max_T=32, temporal_attn_dropout=0.1,
                 multi_depth_layers=None, future_rollout_mode='repeat',
                 use_lora=False, lora_rank=8, lora_alpha=16, lora_dropout=0.05):
        super().__init__()
        init_vjepa2_import(vjepa2_dir)
        self.multi_depth_layers = list(multi_depth_layers) if multi_depth_layers else None
        self.encoder = load_encoder(checkpoint_path, num_context_frames, resolution,
                                     out_layers=self.multi_depth_layers)
        self.freeze_encoder = freeze_encoder
        self.use_lora = use_lora
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            if not use_lora:
                self.encoder.eval()
        # LoRA is injected after the freeze, so only the adapter weights are trainable
        if use_lora:
            apply_lora(self.encoder, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)

        self.embed_dim = 1024
        self.patch_size = 16
        self.tubelet_size = 2
        self.img_size = tuple(img_size)

        # the decoder upsamples the patch grid by exactly 16x, so img_size must equal resolution
        expected_size = (resolution[0], resolution[1])
        if self.img_size != expected_size:
            raise ValueError(
                f"img_size={self.img_size} must equal resolution={expected_size}: the decoder's "
                f"fixed 16x upsampling reaches exactly resolution's own size, with no resize step "
                f"to correct a mismatch."
            )

        self.forecaster = RecurrentGazeForecaster(
            self.embed_dim, hidden_channels=hidden_channels,
            num_attn_layers=temporal_attn_num_layers, num_heads=temporal_attn_num_heads,
            max_T=temporal_attn_max_T, dropout=temporal_attn_dropout,
            num_future_steps=num_future_steps, convlstm_kernel_size=convlstm_kernel_size,
            multi_depth_layers=self.multi_depth_layers, future_rollout_mode=future_rollout_mode,
        )

    def train(self, mode=True):
        super().train(mode)
        # with LoRA the encoder follows the outer train/eval mode (adapter dropout); a fully frozen one stays in eval
        if self.freeze_encoder and not self.use_lora:
            self.encoder.eval()
        return self

    def forward(self, clip):
        """clip: (B, C, T, H, W). Returns (B, num_future_steps, 1, *img_size) logits (pre-sigmoid)."""
        B, C, T, H, W = clip.shape
        # no_grad only for a fully frozen encoder; LoRA parameters need gradients
        if self.freeze_encoder and not self.use_lora:
            with torch.no_grad():
                tokens = self.encoder(clip)
        else:
            tokens = self.encoder(clip)

        Hp, Wp = H // self.patch_size, W // self.patch_size
        Tp = T // self.tubelet_size
        if self.multi_depth_layers:
            # tokens: one (B*Tp, Hp*Wp, embed_dim) tensor per tapped block, stacked on a level axis
            tokens = torch.stack(
                [t.reshape(B, Tp, Hp, Wp, self.embed_dim) for t in tokens], dim=0
            )   # (L, B, Tp, Hp, Wp, embed_dim)
            tokens_seq = tokens.permute(1, 2, 0, 5, 3, 4)   # (B, Tp, L, embed_dim, Hp, Wp)
        else:
            tokens = tokens.reshape(B, Tp, Hp, Wp, self.embed_dim)
            tokens_seq = tokens.permute(0, 1, 4, 2, 3)   # (B, Tp, embed_dim, Hp, Wp)

        return self.forecaster(tokens_seq)   # (B, K, 1, *img_size) -- already at full resolution
