"""Scoring accumulators used by the evaluation scripts."""
import os

import torch

from common.metrics import kldiv, cc, sim, nss, auc_judd, auc_borji, resize_pred


class HeatmapScorer:
    """KL / CC / SIM against the native-resolution ground truth (BDD-A, DR(eye)VE)."""

    def __init__(self, native_size):
        """native_size: (H, W) of the dataset's native gazemap grid; predictions are resized to it
        once (bilinear) before scoring."""
        self.native_size = native_size
        self.metrics = (("kldiv", kldiv), ("cc", cc), ("sim", sim))
        self.sums = {name: 0.0 for name, _ in self.metrics}
        self.count = 0

    def update(self, pred, gt_native):
        bsz = pred.size(0)
        pred_native = resize_pred(pred, size=self.native_size)
        for name, fn in self.metrics:
            self.sums[name] += fn(pred_native, gt_native).item() * bsz
        self.count += bsz

    def results(self):
        return {name: total / self.count for name, total in self.sums.items()}

    def report(self, title, pred_native_size=None):
        res = self.results()
        print(f"\n=== {title} (N={self.count}) ===")
        if pred_native_size:
            print(f"model output = {pred_native_size}   |   evaluation grid = {self.native_size} (native)")
        for name, _ in self.metrics:
            print(f"  {name}: {res[name]:.4f}")
        return res

    def write(self, path, header_lines):
        res = self.results()
        out_dir = os.path.dirname(path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(path, 'w') as f:
            for line in header_lines:
                f.write(line + "\n")
            f.write(f"N: {self.count}\n")
            for name, _ in self.metrics:
                f.write(f"{name}: {res[name]:.4f}\n")
        print(f"Saved results to {path}")


class FixationScorer:
    """KL / CC / SIM against the native heatmap, plus NSS / AUC-Judd / AUC-Borji against the
    binary fixation map (TrafficGaze, which ships raw fixation points)."""

    METRICS = ("kldiv", "cc", "sim", "nss", "auc_j", "auc_b")

    def __init__(self, native_size):
        self.native_size = native_size
        self.sums = {m: 0.0 for m in self.METRICS}
        self.counts = {m: 0 for m in self.METRICS}
        self.count = 0

    def _add(self, name, value, n=1):
        if value == value:                      # skip nan
            self.sums[name] += value * n
            self.counts[name] += n

    def update(self, pred, gt, fix):
        """pred: model output (B,1,h,w) at its native resolution; gt: (B,1,H,W) native heatmap;
        fix: (B,1,H,W) native binary fixation map."""
        bsz = pred.size(0)
        p = resize_pred(pred, size=self.native_size)
        fixf = (fix > 0).float()
        self._add("kldiv", kldiv(p, gt).item(), bsz)
        self._add("cc", cc(p, gt).item(), bsz)
        self._add("sim", sim(p, gt).item(), bsz)
        self._add("nss", float(nss(p, fixf).mean().item()), bsz)
        for b in range(bsz):
            g = torch.Generator(device=p.device)
            g.manual_seed(self.count + b)       # reproducible per sample, independent of batch size
            self._add("auc_j", auc_judd(p[b, 0], fixf[b, 0], g))
            self._add("auc_b", auc_borji(p[b, 0], fixf[b, 0], g))
        self.count += bsz

    def results(self):
        return {m: (self.sums[m] / self.counts[m] if self.counts[m] else float('nan')) for m in self.METRICS}

    def report(self, title, pred_native_size=None):
        res = self.results()
        print(f"\n=== {title} (N={self.count}) ===")
        if pred_native_size:
            print(f"model output = {pred_native_size}   |   evaluation grid = {self.native_size} (native)")
        for m in self.METRICS:
            extra = "" if self.counts[m] == self.count else f"   (defined for {self.counts[m]}/{self.count})"
            print(f"  {m}: {res[m]:.4f}{extra}")
        return res

    def write(self, path, header_lines):
        res = self.results()
        out_dir = os.path.dirname(path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(path, 'w') as f:
            for line in header_lines:
                f.write(line + "\n")
            f.write(f"N: {self.count}\n")
            for m in self.METRICS:
                f.write(f"{m}: {res[m]:.4f}\n")
        print(f"Saved results to {path}")
