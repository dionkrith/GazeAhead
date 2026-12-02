# GazeAhead

Gaze anticipation from driving video on BDD-A, TrafficGaze and DR(eye)VE.

![GazeAhead architecture](assets/framework.png)

## Repository structure

Each dataset has its own config, dataset loader, training script and evaluation script, named
consistently by dataset:
```
GazeAhead/
├── common/      # shared training loop, losses, metrics, scoring
├── configs/     # shared settings + one yaml per dataset
│   ├── base.yaml
│   ├── bdda.yaml
│   ├── trafficgaze.yaml
│   └── dreyeve.yaml
├── datasets/    # one dataset loader per dataset
│   ├── bdda.py
│   ├── trafficgaze.py
│   └── dreyeve.py
├── models/      # GazeAheadNetwork: V-JEPA2 encoder + recurrent gaze forecaster
├── notebooks/   # inference demo
└── scripts/     # one train/eval script pair per dataset
    ├── train_bdda.py
    ├── train_trafficgaze.py
    ├── train_dreyeve.py
    ├── eval_bdda.py
    ├── eval_trafficgaze.py
    └── eval_dreyeve.py
```

## Setup

Requires Python >= 3.11. Tested with PyTorch 2.8.0, CUDA 12.2 (see
https://pytorch.org/get-started/locally/ for other CUDA versions).

Create and activate a conda environment:
```bash
conda create -n gazeahead python=3.11 -y
conda activate gazeahead
```

Clone this repository:
```bash
git clone https://github.com/dionkrith/GazeAhead.git
```

Clone Drive-JEPA (bundles the V-JEPA2 version this repository uses, under `navsim_v1/vjepa2`):
```bash
git clone https://github.com/linhanwang/Drive-JEPA.git
```

In `configs/base.yaml`, set `vjepa2_dir` to the path of V-JEPA2 inside that clone (e.g.
`../Drive-JEPA/navsim_v1/vjepa2`).

Install both sets of dependencies:
```bash
cd GazeAhead && pip install -r requirements.txt && cd ..
cd Drive-JEPA/navsim_v1/vjepa2 && pip install -r requirements.txt && cd -
```

Download the pretrained encoder checkpoint (V-JEPA2's ViT-L architecture, with weights released
by [Drive-JEPA](https://arxiv.org/abs/2601.22032)):
```bash
hf download LinhanWang/Drive-JEPA --repo-type dataset --include "vitl_merge_3dataset_e50.pt" --local-dir ./checkpoints
```

## Data preparation

### BDD-A

Download the dataset from the official source: https://deepdrive.berkeley.edu/

Set `data_root` in `configs/bdda.yaml` to a directory with the following layout:
```
data_root/
├── training/
│   ├── camera_images/
│   │   └── <video_id>_<timestamp>.jpg
│   └── gazemap_images/
│       └── <video_id>_pure_hm_<timestamp>.jpg
├── validation/        (same layout as training/)
└── test/              (same layout as training/)
```

### TrafficGaze

Download the dataset from Hugging Face: https://huggingface.co/datasets/springyu/TrafficGaze
(official source: https://github.com/taodeng/CDNN-traffic-saliency)

Set `data_root` in `configs/trafficgaze.yaml` to a directory with the following layout:
```
data_root/
├── train.json
├── valid.json
├── test.json
├── trafficframe/
│   └── <video_id>/
│       └── <frame_id>.jpg
└── fixdata/
    └── fixdata<video_id>.mat
```

### DR(eye)VE

Request the dataset from the official source: https://aimagelab.ing.unimore.it/imagelab/page.asp?IdPage=8

Set `data_root` in `configs/dreyeve.yaml` to a directory with the following layout:
```
data_root/
├── DReyeVE_training/
│   └── training/
│       └── <video_id>/
│           ├── raw_frames/
│           │   └── <frame_number>.jpg
│           └── gazemap_frames/
│               └── <frame_number>.png
└── DReyeVE_test/
    └── test/
        └── <video_id>/        (same layout as training/<video_id>/)
```

## Training

To train on each dataset, run:
```bash
python scripts/train_bdda.py
python scripts/train_trafficgaze.py
python scripts/train_dreyeve.py
```

Edit the corresponding `configs/*.yaml` to change hyperparameters, or pass
`--config <path/to/other.yaml>` to use a different config file (`configs/base.yaml`'s shared
defaults are always merged in from the same directory as whichever config file is loaded).

## Pretrained checkpoints

Trained forecaster checkpoints are available on the [Releases page](../../releases/tag/checkpoints):

| Dataset | Checkpoint |
| --- | --- |
| BDD-A | [`bdda_gazeahead_best.pt`](../../releases/download/checkpoints/bdda_gazeahead_best.pt) |
| TrafficGaze | [`trafficgaze_gazeahead_best.pt`](../../releases/download/checkpoints/trafficgaze_gazeahead_best.pt) |
| DR(eye)VE | [`dreyeve_gazeahead_best.pt`](../../releases/download/checkpoints/dreyeve_gazeahead_best.pt) |

Download a checkpoint:
```bash
curl -fL -o checkpoints/bdda_gazeahead_best.pt https://github.com/dionkrith/GazeAhead/releases/download/checkpoints/bdda_gazeahead_best.pt
```

```bash
curl -fL -o checkpoints/trafficgaze_gazeahead_best.pt https://github.com/dionkrith/GazeAhead/releases/download/checkpoints/trafficgaze_gazeahead_best.pt
```

```bash
curl -fL -o checkpoints/dreyeve_gazeahead_best.pt https://github.com/dionkrith/GazeAhead/releases/download/checkpoints/dreyeve_gazeahead_best.pt
```

## Evaluation

To evaluate a trained checkpoint, run the matching script with the horizon to score (repeat for
each horizon the model was trained on):
```bash
python scripts/eval_bdda.py        --eval_horizon 15   # repeat with 30, 45
python scripts/eval_trafficgaze.py --eval_horizon 15   # repeat with 30, 45
python scripts/eval_dreyeve.py     --eval_horizon 1    # repeat with 2, 3
```

Each script reports KL-divergence, CC and SIM. TrafficGaze additionally reports NSS, AUC-Judd
and AUC-Borji.

By default this evaluates the released checkpoint (`gazeahead_ckpt` in `configs/<dataset>.yaml`).
To evaluate a model you trained, set `gazeahead_ckpt` to `<out_dir>/forecaster_best.pt`, the file
training saves.

## Inference demo

`notebooks/inference.ipynb` runs a released checkpoint on a few test examples of one dataset
and plots the last observed frame, the future ground truth and the prediction.

## License

Apache License 2.0 -- see [LICENSE](LICENSE).
