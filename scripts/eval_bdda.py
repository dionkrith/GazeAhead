"""Evaluates a trained GazeAheadNetwork checkpoint on BDD-A at one horizon (--eval_horizon 15/30/45)."""
import argparse
import os
import sys

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import cv2
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import load_config
from common.metrics import subsample
from common.scorer import HeatmapScorer
from datasets.bdda import scan_camera_and_gaze_timestamps, IMAGENET_MEAN, IMAGENET_STD
from models.gaze_model import GazeAheadNetwork

_HERE = os.path.dirname(os.path.abspath(__file__))
G_EVAL = (768, 1024)   # native BDD-A gazemap size -- GT needs no resampling at this grid


def load_raw_gt(split_dir, video_id, ts):
    path = os.path.join(split_dir, 'gazemap_images', f'{video_id}_pure_hm_{ts:05d}.jpg')
    gaze = cv2.imread(path, 0)
    if gaze is None:
        raise FileNotFoundError(f"Gazemap not found at {path}")
    return gaze.astype('float32') / 255.0


class BDDASingleHorizonTestDataset(Dataset):
    """Test set indexed at a single eval_horizon (frame offset) instead of step_offsets."""

    def __init__(self, data_root, eval_horizon, context_offsets, img_size=(256, 512)):
        self.eval_horizon = eval_horizon
        self.context_offsets = tuple(context_offsets)
        self.split_dir = os.path.join(data_root, 'test')
        self.img_size = img_size
        self.camera_timestamps, gaze_timestamps = scan_camera_and_gaze_timestamps(self.split_dir)
        self.gaze_timestamp_sets = {vid: set(ts) for vid, ts in gaze_timestamps.items()}
        self.img_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.index = self._build_index()
        print(f"BDD-A test: {len(self.camera_timestamps)} videos, {len(self.index)} examples "
              f"(horizon +{eval_horizon / 30:.1f} s)")

    def _build_index(self):
        min_context_end_pos = max(self.context_offsets)
        index = []
        for vid, cam_ts in self.camera_timestamps.items():
            gaze_set = self.gaze_timestamp_sets.get(vid)
            if not gaze_set:
                continue
            for context_end_pos in range(min_context_end_pos, len(cam_ts)):
                target_pos = context_end_pos + self.eval_horizon
                if target_pos >= len(cam_ts):
                    continue
                target_ts = cam_ts[target_pos]
                if target_ts not in gaze_set:
                    continue
                context_frame_ids = [cam_ts[context_end_pos - off] for off in self.context_offsets]
                index.append((vid, context_frame_ids, target_ts))
        return index

    def __len__(self):
        return len(self.index)

    def _load_frame(self, video_id, frame_id):
        path = os.path.join(self.split_dir, 'camera_images', f'{video_id}_{frame_id:05d}.jpg')
        return self.img_transform(Image.open(path).convert('RGB'))

    def __getitem__(self, idx):
        video_id, context_frame_ids, target_ts = self.index[idx]
        frames = [self._load_frame(video_id, frame_id) for frame_id in context_frame_ids]
        clip = torch.stack(frames, dim=1)   # (C, T, H, W)
        gt_raw = torch.from_numpy(load_raw_gt(self.split_dir, video_id, target_ts)).unsqueeze(0)
        return clip, gt_raw


@torch.no_grad()
def evaluate(args, eval_horizon, limit=0):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    step_offsets = list(args.step_offsets)
    assert eval_horizon in step_offsets, (
        f"eval_horizon={eval_horizon} not in step_offsets={step_offsets}"
    )
    step_index = step_offsets.index(eval_horizon)
    num_future_steps = len(step_offsets)

    test_dataset = BDDASingleHorizonTestDataset(
        args.data_root, eval_horizon, args.context_offsets, img_size=tuple(args.img_size))
    loader = DataLoader(subsample(test_dataset, limit), batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True)

    model = GazeAheadNetwork(
        vjepa2_dir=args.vjepa2_dir,
        checkpoint_path=args.checkpoint_path,
        img_size=tuple(args.img_size),
        freeze_encoder=True,
        hidden_channels=args.get('hidden_channels', 128),
        temporal_attn_num_layers=args.temporal_attn_num_layers,
        temporal_attn_num_heads=args.temporal_attn_num_heads,
        temporal_attn_max_T=args.temporal_attn_max_T,
        temporal_attn_dropout=args.temporal_attn_dropout,
        num_future_steps=num_future_steps,
        convlstm_kernel_size=args.get('convlstm_kernel_size', 3),
        multi_depth_layers=args.get('multi_depth_layers', None),
        future_rollout_mode=args.get('future_rollout_mode', 'residual'),
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    ).to(device)

    ckpt = torch.load(args.gazeahead_ckpt, map_location=device)
    model.forecaster.load_state_dict(ckpt["forecaster_state_dict"])
    if args.use_lora:
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model.encoder, ckpt["encoder_lora_state_dict"], adapter_name="default")
    model.eval()

    scorer = HeatmapScorer(native_size=G_EVAL)
    for clip, gt_raw in tqdm(loader, desc=f"Evaluating h={eval_horizon}"):
        clip, gt_raw = clip.to(device), gt_raw.to(device)
        out = model(clip)   # (B, K, 1, H, W)
        assert out.shape[1] == num_future_steps, (
            f"expected {num_future_steps} rollout steps, got {out.shape[1]} -- gazeahead_ckpt and "
            f"step_offsets disagree"
        )
        out = torch.sigmoid(out[:, step_index])
        scorer.update(out, gt_raw)

    scorer.report(f"GazeAhead BDD-A h={eval_horizon} test (step {step_index} of {num_future_steps}-step checkpoint)",
                  pred_native_size=tuple(args.img_size))
    if args.output:
        scorer.write(args.output, [f"gazeahead_ckpt: {args.gazeahead_ckpt}", f"data_root: {args.data_root}",
                                    f"eval_horizon: {eval_horizon}", f"step_offsets: {step_offsets}"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval_horizon', type=int, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parsed = parser.parse_args()

    args = load_config(os.path.join(_HERE, '..', 'configs', 'bdda.yaml'))
    evaluate(args, parsed.eval_horizon, limit=parsed.limit)


if __name__ == '__main__':
    main()
