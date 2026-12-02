"""Trains GazeAheadNetwork on TrafficGaze (configs/trafficgaze.yaml)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import load_config
from common.train import train
from datasets.trafficgaze import TrafficGazeDataset

_HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    args = load_config(os.path.join(_HERE, '..', 'configs', 'trafficgaze.yaml'))

    train_dataset = TrafficGazeDataset(
        args.data_root, 'train', args.context_offsets, args.step_offsets,
        img_size=tuple(args.img_size), stride=args.stride)
    val_dataset = TrafficGazeDataset(
        args.data_root, 'val', args.context_offsets, args.step_offsets,
        img_size=tuple(args.img_size), stride=args.stride)

    train(args, train_dataset, val_dataset)


if __name__ == '__main__':
    main()
