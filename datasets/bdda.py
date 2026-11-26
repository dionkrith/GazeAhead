"""BDD-A dataset. Expected layout (official release format):
<data_root>/{training,validation,test}/camera_images/<video_id>_<timestamp:05d>.jpg
<data_root>/{training,validation,test}/gazemap_images/<video_id>_pure_hm_<timestamp:05d>.jpg"""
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

SPLIT_DIRS = {'train': 'training', 'val': 'validation', 'test': 'test'}
_NAME_RE = re.compile(r'^(.+)_(\d{5})\.jpg$')


def scan_camera_and_gaze_timestamps(split_dir):
    """{video_id: sorted timestamps} for camera_images/, {video_id: set(timestamps)} for
    gazemap_images/ -- NOT intersected; gaze is checked by set membership wherever a caller
    actually needs it, not pre-filtered here."""
    cam_dir = os.path.join(split_dir, 'camera_images')
    gaze_dir = os.path.join(split_dir, 'gazemap_images')

    def _index(d, strip_suffix=None):
        index = {}
        for fname in os.listdir(d):
            m = _NAME_RE.match(fname)
            if not m:
                continue
            vid, ts = m.group(1), int(m.group(2))
            if strip_suffix and vid.endswith(strip_suffix):
                vid = vid[:-len(strip_suffix)]
            index.setdefault(vid, set()).add(ts)
        return index

    cam_index = _index(cam_dir)
    gaze_index = _index(gaze_dir, strip_suffix='_pure_hm')
    camera_timestamps = {vid: sorted(ts) for vid, ts in cam_index.items() if ts}
    gaze_timestamp_sets = {vid: ts for vid, ts in gaze_index.items() if ts}
    return camera_timestamps, gaze_timestamp_sets


class BDDADataset(Dataset):
    """8 context frames, position-spaced to approximate 0.5s of observed history (offsets given
    explicitly, e.g. (15,13,11,9,6,4,2,0) reaching exactly t-15) -> one gaze heatmap per horizon in
    step_offsets (e.g. [15, 30, 45] for a model trained at 0.5/1.0/1.5s @ 30fps)."""

    def __init__(self, data_root, split, context_offsets, step_offsets,
                 img_size=(256, 512), stride=1):
        self.split_dir = os.path.join(data_root, SPLIT_DIRS[split])
        self.split = split
        self.img_size = img_size
        self.stride = stride
        self.context_offsets = tuple(context_offsets)
        self.step_offsets = tuple(step_offsets)
        self.camera_timestamps, gaze_timestamps = scan_camera_and_gaze_timestamps(self.split_dir)
        self.gaze_timestamp_sets = {vid: set(ts) for vid, ts in gaze_timestamps.items()}
        self.img_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.index = self._build_index()
        print(f"BDDADataset ({self.split_dir}): {len(self.camera_timestamps)} videos, "
              f"{len(self.index)} usable examples, step_offsets={self.step_offsets}")

    def _build_index(self):
        min_context_end_pos = max(self.context_offsets)
        step = 1 if self.split == 'test' else self.stride
        index = []
        for vid, cam_ts in self.camera_timestamps.items():
            gaze_set = self.gaze_timestamp_sets.get(vid)
            if not gaze_set:
                continue
            for context_end_pos in range(min_context_end_pos, len(cam_ts), step):
                target_positions = [context_end_pos + off for off in self.step_offsets]
                if any(p >= len(cam_ts) or cam_ts[p] not in gaze_set for p in target_positions):
                    continue
                target_frame_ids = [cam_ts[p] for p in target_positions]
                context_frame_ids = [cam_ts[context_end_pos - off] for off in self.context_offsets]
                index.append((vid, context_frame_ids, target_frame_ids))
        return index

    def __len__(self):
        return len(self.index)

    def _load_frame(self, video_id, frame_id):
        path = os.path.join(self.split_dir, 'camera_images', f'{video_id}_{frame_id:05d}.jpg')
        return self.img_transform(Image.open(path).convert('RGB'))

    def _load_gazemap(self, video_id, frame_id):
        path = os.path.join(self.split_dir, 'gazemap_images', f'{video_id}_pure_hm_{frame_id:05d}.jpg')
        gaze = cv2.imread(path, 0)
        if gaze is None:
            raise FileNotFoundError(f"Gazemap not found for {video_id} frame_id={frame_id}")
        gaze = cv2.resize(gaze, self.img_size[::-1], interpolation=cv2.INTER_CUBIC)
        return gaze.astype('float32') / 255.0

    def __getitem__(self, idx):
        video_id, context_frame_ids, target_frame_ids = self.index[idx]
        frames = [self._load_frame(video_id, frame_id) for frame_id in context_frame_ids]
        clip = torch.stack(frames, dim=1)   # (C, T, H, W)
        target_maps = [self._load_gazemap(video_id, frame_id) for frame_id in target_frame_ids]
        gt = torch.from_numpy(np.stack(target_maps)).unsqueeze(1)   # (K, 1, H, W)
        return clip, gt
