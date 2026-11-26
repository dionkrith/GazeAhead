"""Dataset-agnostic scoring primitives: KL-divergence, CC, SIM, NSS, AUC-Judd, AUC-Borji."""
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

_EPS = 1e-8


def _flatten_spatial(x):
    return x.squeeze(1) if x.dim() == 4 else x


def kldiv(pred, gt, eps=_EPS):
    """Forward KL divergence D_KL(gt || pred): both pred and gt are re-normalized to sum to 1 over
    the spatial dimensions before the divergence is computed, so any positively-scaled input
    (e.g. a gazemap scaled to [0,1] rather than a true probability distribution) is handled
    correctly."""
    pred, gt = _flatten_spatial(pred), _flatten_spatial(gt)
    B = pred.shape[0]
    pred = pred / (pred.reshape(B, -1).sum(dim=1).view(B, 1, 1) + eps)
    gt = gt / (gt.reshape(B, -1).sum(dim=1).view(B, 1, 1) + eps)
    return torch.mean(torch.sum((gt * torch.log(eps + gt / (pred + eps))).reshape(B, -1), dim=1))


def cc(pred, gt):
    pred, gt = _flatten_spatial(pred), _flatten_spatial(gt)
    B = pred.shape[0]
    p, g = pred.reshape(B, -1), gt.reshape(B, -1)
    p_n = (p - p.mean(dim=1, keepdim=True)) / (p.std(dim=1, keepdim=True) + _EPS)
    g_n = (g - g.mean(dim=1, keepdim=True)) / (g.std(dim=1, keepdim=True) + _EPS)
    ab, aa, bb = (p_n * g_n).sum(dim=1), (p_n * p_n).sum(dim=1), (g_n * g_n).sum(dim=1)
    return torch.mean(ab / torch.sqrt(aa * bb + _EPS))


def sim(pred, gt, eps=_EPS):
    pred, gt = _flatten_spatial(pred), _flatten_spatial(gt)
    B = pred.shape[0]
    p = pred.reshape(B, -1) / (pred.reshape(B, -1).sum(dim=1, keepdim=True) + eps)
    g = gt.reshape(B, -1) / (gt.reshape(B, -1).sum(dim=1, keepdim=True) + eps)
    return torch.mean(torch.sum(torch.min(p, g), dim=1))


def nss(pred, fixation_mask, eps=_EPS):
    """Z-score the map (unbiased std), mean over the fixated pixels, per sample."""
    pred = pred.squeeze(1) if pred.dim() == 4 else pred
    fixation_mask = fixation_mask.squeeze(1) if fixation_mask.dim() == 4 else fixation_mask
    B = pred.shape[0]
    p = pred.reshape(B, -1)
    f = fixation_mask.reshape(B, -1)
    p_norm = (p - p.mean(dim=1, keepdim=True)) / (p.std(dim=1, keepdim=True) + eps)
    return (p_norm * f).sum(dim=1) / (f.sum(dim=1) + eps)     # (B,)


def _minmax(s):
    return (s - s.min()) / (s.max() - s.min())


def auc_judd(pred, fixation_mask, generator, jitter=True):
    """AUC-Judd: jitter, min-max normalize, thresholds at the saliency values of the fixations
    (descending), tp = i/N, fp = (pixels>=thr - i)/(Npix - N), then trapz(fp, tp).
    pred, fixation_mask: (H, W) tensors on the same device. Returns a float, or nan without
    fixations."""
    s = pred.reshape(-1).double()
    f = fixation_mask.reshape(-1) > 0
    n_fix = int(f.sum())
    if n_fix == 0:
        return float('nan')
    if jitter:
        s = s + torch.rand(s.shape, generator=generator, device=s.device, dtype=s.dtype) / 1e7
    s = _minmax(s)
    n_pix = s.numel()
    s_th, _ = torch.sort(s[f], descending=True)
    s_sorted, _ = torch.sort(s)
    above = n_pix - torch.searchsorted(s_sorted, s_th, right=False)        # pixels with S >= thresh
    i = torch.arange(1, n_fix + 1, device=s.device, dtype=s.dtype)
    zero, one = torch.zeros(1, device=s.device, dtype=s.dtype), torch.ones(1, device=s.device, dtype=s.dtype)
    tp = torch.cat([zero, i / n_fix, one])
    fp = torch.cat([zero, (above.to(s.dtype) - i) / (n_pix - n_fix), one])
    return float(torch.trapz(tp, fp))


def auc_borji(pred, fixation_mask, generator, n_splits=100, step=0.1):
    """AUC-Borji: min-max normalize; for each of n_splits draw n_fix random pixels uniformly from
    all pixels; thresholds = multiples of `step` from 0 up to 1, descending; tp = mean(S_fix >=
    thr), fp = mean(S_rand >= thr); trapz per split, mean over splits. Returns a float, or nan when
    there is <=1 fixation."""
    s = pred.reshape(-1).double()
    f = fixation_mask.reshape(-1) > 0
    n_fix = int(f.sum())
    if n_fix <= 1:
        return float('nan')
    s = _minmax(s)
    s_th = s[f]                                                             # (n_fix,)
    r = torch.randint(0, s.numel(), (n_fix, n_splits), generator=generator, device=s.device)
    rand = s[r]                                                             # (n_fix, n_splits)
    grid = torch.arange(int(round(1.0 / step)) + 1, device=s.device, dtype=s.dtype) * step
    grid = torch.flip(grid, dims=[0])                                       # descending
    tp_k = (s_th[None, :] >= grid[:, None]).double().mean(dim=1)            # (K,)
    fp_ks = (rand[None, :, :] >= grid[:, None, None]).double().mean(dim=1)  # (K, n_splits)
    zero = torch.zeros(1, n_splits, device=s.device, dtype=s.dtype)
    one = torch.ones(1, n_splits, device=s.device, dtype=s.dtype)
    tp = torch.cat([zero, tp_k[:, None].expand(-1, n_splits), one], dim=0)  # (K+2, n_splits)
    fp = torch.cat([zero, fp_ks, one], dim=0)
    return float(torch.trapz(tp, fp, dim=0).mean())


def subsample(dataset, limit):
    """Evenly spaced subset of at most `limit` samples. limit=None/0 -> everything."""
    if not limit or limit >= len(dataset):
        return dataset
    step = max(1, len(dataset) // limit)
    return Subset(dataset, list(range(0, len(dataset), step))[:limit])


def resize_pred(pred, size):
    """(B,H,W) or (B,1,H,W) prediction -> (B,1,*size), bilinear."""
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    if tuple(pred.shape[-2:]) == tuple(size):
        return pred.float()
    return F.interpolate(pred.float(), size=size, mode='bilinear', align_corners=False)
