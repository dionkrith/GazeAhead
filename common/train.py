"""Shared training loop for GazeAheadNetwork, used identically across BDD-A, TrafficGaze and DR(eye)VE."""
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.losses import saliency_loss, saliency_loss_multi_step
from common.metrics import kldiv, cc
from models.gaze_model import GazeAheadNetwork


def train(args, train_dataset, val_dataset):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_enabled = args.amp and device.type == 'cuda'

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    num_future_steps = len(args.step_offsets) if args.step_offsets else args.get('num_future_steps', 3)
    model = GazeAheadNetwork(
        vjepa2_dir=args.vjepa2_dir,
        checkpoint_path=args.checkpoint_path,
        img_size=tuple(args.img_size),
        freeze_encoder=True,
        hidden_channels=args.get('hidden_channels', 128),
        temporal_attn_num_layers=args.get('temporal_attn_num_layers', 2),
        temporal_attn_num_heads=args.get('temporal_attn_num_heads', 4),
        temporal_attn_max_T=args.get('temporal_attn_max_T', 32),
        temporal_attn_dropout=args.get('temporal_attn_dropout', 0.1),
        num_future_steps=num_future_steps,
        convlstm_kernel_size=args.get('convlstm_kernel_size', 3),
        multi_depth_layers=args.get('multi_depth_layers', None),
        future_rollout_mode=args.get('future_rollout_mode', 'residual'),
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    ).to(device)

    trainable_named_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    print("\nTrainable parameters:")
    for name, p in trainable_named_params:
        print(f"  {name:70s} {p.numel():,}")
    trainable_params = [p for _, p in trainable_named_params]
    total = sum(p.numel() for p in model.parameters())
    trainable_total = sum(p.numel() for p in trainable_params)
    print(f"\nTrainable params: {trainable_total:,} of {total:,} total\n")

    if args.use_lora:
        encoder_trainable = [name for name, p in model.encoder.named_parameters() if p.requires_grad]
        unexpected = [name for name in encoder_trainable if "lora_" not in name]
        assert not unexpected, "Non-LoRA encoder parameters are trainable:\n" + "\n".join(unexpected)

    # lr = lr_base * effective_batch_size / 8
    lr = args.lr_base * args.batch_size / 8
    steps_per_epoch = len(train_loader)
    max_steps = args.max_epochs * steps_per_epoch
    val_check_steps = max(1, int(steps_per_epoch * args.val_check_interval))

    optimizer = torch.optim.AdamW(trainable_params, lr=lr,
                                   weight_decay=args.weight_decay, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=max_steps, power=1.0)
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)

    os.makedirs(args.out_dir, exist_ok=True)
    best_val_kldiv = float('inf')
    checks_without_improvement = 0
    global_step = 0

    # Whether checkpoint selection uses the AVERAGE KLdiv/CC across all K future steps (matching
    # what saliency_loss_multi_step trains against) instead of only the last (longest-horizon)
    # step.
    val_all_steps = args.get('val_all_steps', False)

    def run_validation():
        model.eval()
        val_kldivs, val_ccs = [], []
        with torch.no_grad():
            for clip, gt in val_loader:
                clip, gt = clip.to(device), gt.to(device)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp_enabled):
                    out = torch.sigmoid(model(clip))
                if val_all_steps:
                    K = out.shape[1]
                    step_kldivs = [kldiv(out[:, k], gt[:, k]).item() for k in range(K)]
                    step_ccs = [cc(out[:, k], gt[:, k]).item() for k in range(K)]
                    val_kldivs.append(sum(step_kldivs) / K)
                    val_ccs.append(sum(step_ccs) / K)
                else:
                    # report on the LAST future step -- the one aligned with the model's own
                    # reported horizon; the intermediate steps are a training-time regularizer.
                    out, gt = out[:, -1], gt[:, -1]
                    val_kldivs.append(kldiv(out, gt).item())
                    val_ccs.append(cc(out, gt).item())
        model.train()
        return sum(val_kldivs) / len(val_kldivs), sum(val_ccs) / len(val_ccs)

    print(f"use_lora={args.use_lora}  lr={lr:.2e}  max_steps={max_steps}  "
          f"val_check_steps={val_check_steps} "
          f"(~{args.val_check_interval * 100:.0f}% of {steps_per_epoch} steps/epoch)")

    def save_checkpoint(ckpt_path):
        from peft import get_peft_model_state_dict

        state = {
            "forecaster_state_dict": model.forecaster.state_dict(),
            "encoder_lora_state_dict": (
                get_peft_model_state_dict(model.encoder, adapter_name="default")
                if args.use_lora else None
            ),
            "lora_config": {
                "rank": args.lora_rank,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "target_modules": ["qkv"],
            },
        }
        torch.save(state, ckpt_path)

    stop = False
    for epoch in range(args.max_epochs):
        if stop:
            break
        model.train()
        for batch_idx, (clip, gt) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            clip, gt = clip.to(device), gt.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp_enabled):
                out = torch.sigmoid(model(clip))
                loss = saliency_loss_multi_step(out, gt) if out.shape[1] > 1 else saliency_loss(out[:, 0], gt[:, 0])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1

            is_epoch_end = (batch_idx + 1) == steps_per_epoch
            if global_step % val_check_steps == 0 or is_epoch_end:
                val_kldiv, val_cc = run_validation()
                print(f"[step {global_step}] train_loss={loss.item():.4f} "
                      f"val_kldiv={val_kldiv:.4f} val_cc={val_cc:.4f}")

                if val_kldiv < best_val_kldiv - args.min_delta:
                    best_val_kldiv = val_kldiv
                    checks_without_improvement = 0
                    ckpt_path = os.path.join(args.out_dir, 'forecaster_best.pt')
                    save_checkpoint(ckpt_path)
                    print(f"  New best val_kldiv={val_kldiv:.4f}, saved to {ckpt_path}")
                else:
                    checks_without_improvement += 1
                    if checks_without_improvement >= args.patience:
                        print(f"No improvement for {args.patience} checks "
                              f"(best={best_val_kldiv:.4f}), stopping early.")
                        stop = True
                        break
