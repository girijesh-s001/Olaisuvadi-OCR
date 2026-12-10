"""CenterNet losses: focal loss on heatmaps + L1 on size / offset."""
import torch


def focal_loss(logits, gt):
    p = logits.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    pl = torch.log(p) * (1 - p) ** 2 * pos
    nl = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * (1 - pos)
    return -(pl.sum() + nl.sum()) / pos.sum().clamp(min=1)


def total_loss(out, hm, reg, mask):
    lh = focal_loss(out[0], hm)
    m = mask.unsqueeze(1)
    n = m.sum().clamp(min=1)
    p = out[1].float()
    lwh = (torch.abs(p[:, :2] - reg[:, :2]) * m).sum() / n
    lof = (torch.abs(p[:, 2:] - reg[:, 2:]) * m).sum() / n
    return lh + 0.1 * lwh + lof, (lh.item(), lwh.item(), lof.item())
