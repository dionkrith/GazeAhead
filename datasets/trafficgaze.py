"""TrafficGaze dataset. Expected layout (official release format):
<data_root>/{train,valid,test}.json   (one JSON string per line, e.g. "01/000006.jpg")
<data_root>/trafficframe/<video_id:02d>/<frame_id:06d>.jpg
<data_root>/fixdata/fixdata<video_id>.mat"""
import functools
import json
import os
import re

import cv2
import numpy as np
import scipy.io as sio
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

GT_SHAPE = (720, 1280)          # native fixation canvas (rows, cols)
SIGMA = 40
_SPLIT_FILES = {'train': 'train.json', 'val': 'valid.json', 'test': 'test.json'}
_FRAME_RE = re.compile(r'^(\d{6})\.jpg$')


@functools.lru_cache(maxsize=32)
def _load_fixdata(root, video_id):
    return sio.loadmat(os.path.join(root, 'fixdata', f'fixdata{video_id}.mat'))['fixdata']


def fixation_points(root, video_id, frame_id):
    """(rows, cols) integer fixation coordinates on the 720x1280 canvas, from fixdata[frame-1]."""
    d = _load_fixdata(root, video_id)[frame_id - 1][0]
    return d[:, 3].astype('int'), d[:, 2].astype('int')


def native_fixation_mask(root, video_id, frame_id):
    rows, cols = fixation_points(root, video_id, frame_id)
    mask = np.zeros(GT_SHAPE, dtype='float32')
    for x, y in zip(rows, cols):
        if 0 <= x < GT_SHAPE[0] and 0 <= y < GT_SHAPE[1]:
            mask[x, y] = 1
    return mask


def native_heatmap(mask):
    """Gaussian-blurred native heatmap, min-max normalized (no resize)."""
    g = gaussian_filter(mask, SIGMA).astype('float32')
    return (g - g.min()) / (g.max() - g.min()) if g.max() > 0 else g


def model_res_heatmap(mask, img_size):
    """Blur, bicubic resize to img_size, min-max normalize."""
    g = gaussian_filter(mask, SIGMA)
    g = cv2.resize(g, (img_size[1], img_size[0]), interpolation=cv2.INTER_CUBIC).astype('float32')
    return (g - g.min()) / (g.max() - g.min()) if g.max() > 0 else g


def native_targets(root, video_id, frame_id):
    """Scoring targets: (native heatmap (1,720,1280) float32, binary native fixation map
    (1,720,1280) uint8)."""
    mask = native_fixation_mask(root, video_id, frame_id)
    return (torch.from_numpy(native_heatmap(mask)).unsqueeze(0),
            torch.from_numpy(mask.astype('uint8')).unsqueeze(0))


def frame_path(root, video_id, frame_id):
    return os.path.join(root, 'trafficframe', f'{video_id:02d}', f'{frame_id:06d}.jpg')


def scan_split(root, split):
    """-> (camera {video: sorted frame ids}, labeled {video: set of labeled frame ids})."""
    with open(os.path.join(root, _SPLIT_FILES[split])) as f:
        names = [json.loads(line) for line in f if line.strip()]
    labeled = {}
    for name in names:                                   # "01/000006.jpg"
        labeled.setdefault(int(name[0:2]), set()).add(int(name[3:9]))
    camera = {}
    for vid in sorted(labeled):
        d = os.path.join(root, 'trafficframe', f'{vid:02d}')
        camera[vid] = sorted(int(m.group(1)) for m in (_FRAME_RE.match(x) for x in os.listdir(d)) if m)
    return camera, labeled


class TrafficGazeDataset(Dataset):
    """8 context frames, position-spaced to approximate 0.5s of observed history -> one gaze
    heatmap per horizon in step_offsets. With native_eval=True, returns the native
    720x1280 heatmap and binary fixation map instead (for evaluation)."""

    def __init__(self, data_root, split, context_offsets, step_offsets,
                 img_size=(256, 512), stride=1, native_eval=False):
        assert split in _SPLIT_FILES, split
        self.root = data_root
        self.split = split
        self.img_size = tuple(img_size)
        self.stride = stride
        self.native_eval = native_eval
        self.context_offsets = tuple(context_offsets)
        self.step_offsets = tuple(step_offsets)
        self.img_transform = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.camera, self.labeled = scan_split(data_root, split)
        self.index = self._build_index()

    def _build_index(self):
        min_pos = max(self.context_offsets)
        step = 1 if self.split == 'test' else self.stride
        index, skipped_no_fix, gappy = [], 0, 0
        for vid in sorted(self.labeled):
            cam = self.camera[vid]
            if cam != list(range(cam[0], cam[0] + len(cam))):
                gappy += 1
            for context_end_pos in range(min_pos, len(cam), step):
                target_positions = [context_end_pos + off for off in self.step_offsets]
                if any(p >= len(cam) for p in target_positions):
                    continue
                target_frame_ids = [cam[p] for p in target_positions]
                if any(fid not in self.labeled[vid] or len(fixation_points(self.root, vid, fid)[0]) == 0
                       for fid in target_frame_ids):
                    skipped_no_fix += 1
                    continue
                context_frame_ids = [cam[context_end_pos - off] for off in self.context_offsets]
                index.append((vid, context_frame_ids, target_frame_ids))
        print(f"TrafficGazeDataset ({self.split}): {len(self.labeled)} videos, {len(index)} usable examples"
              f" | skipped {skipped_no_fix} without fixations | videos with non-contiguous frame ids: {gappy}")
        return index

    def __len__(self):
        return len(self.index)

    def _load_frame(self, video_id, frame_id):
        return self.img_transform(Image.open(frame_path(self.root, video_id, frame_id)).convert('RGB'))

    def __getitem__(self, idx):
        video_id, context_frame_ids, target_frame_ids = self.index[idx]
        clip = torch.stack([self._load_frame(video_id, fid) for fid in context_frame_ids], dim=1)   # (C, T, H, W)
        if self.native_eval:
            target_masks = [native_fixation_mask(self.root, video_id, fid) for fid in target_frame_ids]
            heat = torch.from_numpy(np.stack([native_heatmap(m) for m in target_masks])).unsqueeze(1)  # (K,1,H,W)
            fix = torch.from_numpy(np.stack([m.astype('uint8') for m in target_masks])).unsqueeze(1)   # (K,1,H,W)
            return clip, heat, fix
        target_maps = [model_res_heatmap(native_fixation_mask(self.root, video_id, fid), self.img_size)
                       for fid in target_frame_ids]
        gt = torch.from_numpy(np.stack(target_maps)).unsqueeze(1)   # (K, 1, H, W)
        return clip, gt
