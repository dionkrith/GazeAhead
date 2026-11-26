"""DR(eye)VE dataset. Expected layout (plain unzip of the official release):
<data_root>/DReyeVE_training/training/<video_id>/{raw_frames,gazemap_frames}/<frame_number:06d>.{jpg,png}
<data_root>/DReyeVE_test/test/<video_id>/... (same layout)"""
import os
import re

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_NAME_RE_6 = re.compile(r'^(\d{6})\.(jpg|png)$')
TRAIN_VAL_BOUNDARY = 34
_RAW_SPLIT_ROOTS = {'train': 'DReyeVE_training/training', 'val': 'DReyeVE_training/training',
                     'test': 'DReyeVE_test/test'}


def split_dir_for(data_root, mode):
    return os.path.join(data_root, _RAW_SPLIT_ROOTS[mode])


def _scan_video_dirs(split_dir):
    """{video_id: sorted available frame numbers} from raw_frames/, {video_id: set(frame numbers)}
    from gazemap_frames/ -- NOT intersected; gaze is checked by set membership wherever a caller
    actually needs it."""
    camera_frames, gaze_frames = {}, {}
    if not os.path.isdir(split_dir):
        return camera_frames, gaze_frames
    for video_id in sorted(os.listdir(split_dir)):
        video_dir = os.path.join(split_dir, video_id)
        if not os.path.isdir(video_dir):
            continue
        cam_dir = os.path.join(video_dir, 'raw_frames')
        gaze_dir = os.path.join(video_dir, 'gazemap_frames')
        cam_ts = {int(m.group(1)) for f in (os.listdir(cam_dir) if os.path.isdir(cam_dir) else [])
                  for m in [_NAME_RE_6.match(f)] if m}
        gaze_ts = {int(m.group(1)) for f in (os.listdir(gaze_dir) if os.path.isdir(gaze_dir) else [])
                   for m in [_NAME_RE_6.match(f)] if m}
        if cam_ts:
            camera_frames[video_id] = sorted(cam_ts)
        if gaze_ts:
            gaze_frames[video_id] = gaze_ts
    return camera_frames, gaze_frames


def scan_frames_and_gaze(data_root, mode):
    """mode in {'train','val','test'}. train/val both read DReyeVE_training/training/, filtered by
    video id against TRAIN_VAL_BOUNDARY; test reads DReyeVE_test/test/ wholly."""
    split_dir = split_dir_for(data_root, mode)
    camera_frames, gaze_frames = _scan_video_dirs(split_dir)
    if mode not in ('train', 'val'):
        return camera_frames, gaze_frames

    def _keep(video_id):
        try:
            vid_num = int(video_id)
        except ValueError:
            return False
        is_train_id = vid_num <= TRAIN_VAL_BOUNDARY
        return is_train_id if mode == 'train' else not is_train_id

    camera_frames = {vid: ts for vid, ts in camera_frames.items() if _keep(vid)}
    gaze_frames = {vid: ts for vid, ts in gaze_frames.items() if _keep(vid)}
    return camera_frames, gaze_frames


class DReyeVEDataset(Dataset):
    """8 context frames, grid-step-spaced across DR(eye)VE's native ~0.6s sampling interval -> one
    gaze heatmap per horizon in step_offsets (grid-step units)."""

    def __init__(self, data_root, split, context_offsets, step_offsets,
                 img_size=(256, 512), stride=1):
        self.split = split
        self.img_size = img_size
        self.stride = stride
        self.context_offsets = tuple(context_offsets)
        self.step_offsets = tuple(step_offsets)
        self.split_dir = split_dir_for(data_root, split)
        self.camera_frames, gaze_frames = scan_frames_and_gaze(data_root, split)
        self.gaze_frame_sets = {vid: set(ts) for vid, ts in gaze_frames.items()}
        self.img_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.index = self._build_index()
        print(f"DReyeVEDataset ({self.split_dir}): {len(self.camera_frames)} videos, "
              f"{len(self.index)} usable examples, step_offsets={self.step_offsets}")

    def _build_index(self):
        min_context_end_pos = max(self.context_offsets)
        step = 1 if self.split == 'test' else self.stride
        index = []
        for vid, frames in self.camera_frames.items():
            gaze_set = self.gaze_frame_sets.get(vid)
            if not gaze_set:
                continue
            for context_end_pos in range(min_context_end_pos, len(frames), step):
                target_positions = [context_end_pos + off for off in self.step_offsets]
                if any(p >= len(frames) or frames[p] not in gaze_set for p in target_positions):
                    continue
                target_frame_ids = [frames[p] for p in target_positions]
                context_frame_ids = [frames[context_end_pos - off] for off in self.context_offsets]
                index.append((vid, context_frame_ids, target_frame_ids))
        return index

    def __len__(self):
        return len(self.index)

    def _load_frame(self, video_id, frame_number):
        path = os.path.join(self.split_dir, video_id, 'raw_frames', f'{frame_number:06d}.jpg')
        return self.img_transform(Image.open(path).convert('RGB'))

    def _load_gazemap(self, video_id, frame_number):
        path = os.path.join(self.split_dir, video_id, 'gazemap_frames', f'{frame_number:06d}.png')
        gaze = cv2.imread(path, 0)
        if gaze is None:
            raise FileNotFoundError(f"Gazemap not found for {video_id} frame_number={frame_number}")
        gaze = cv2.resize(gaze, self.img_size[::-1], interpolation=cv2.INTER_CUBIC)
        return gaze.astype('float32') / 255.0

    def __getitem__(self, idx):
        video_id, context_frame_ids, target_frame_ids = self.index[idx]
        frames = [self._load_frame(video_id, frame_id) for frame_id in context_frame_ids]
        clip = torch.stack(frames, dim=1)   # (C, T, H, W)
        target_maps = [self._load_gazemap(video_id, frame_id) for frame_id in target_frame_ids]
        gt = torch.from_numpy(np.stack(target_maps)).unsqueeze(1)   # (K, 1, H, W)
        return clip, gt
