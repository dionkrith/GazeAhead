"""Training loss: KL-divergence + (1 - correlation coefficient), applied per future step and
averaged."""
from common.metrics import kldiv, cc


def saliency_loss(pred, gt, kl_weight=1.0, cc_weight=1.0):
    return kl_weight * kldiv(pred, gt) + cc_weight * (1 - cc(pred, gt))


def saliency_loss_multi_step(out, gt, kl_weight=1.0, cc_weight=1.0):
    """out, gt: (B, K, 1, H, W). Averages saliency_loss across all K future steps, unweighted."""
    K = out.shape[1]
    return sum(saliency_loss(out[:, k], gt[:, k], kl_weight, cc_weight) for k in range(K)) / K
