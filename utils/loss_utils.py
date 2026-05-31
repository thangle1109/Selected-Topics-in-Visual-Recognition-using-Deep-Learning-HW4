import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import mse_loss

def edge_loss(pred, target):
    def sobel(x):
        sobel_x = torch.tensor([[1, 0, -1],
                                [2, 0, -2],
                                [1, 0, -1]], dtype=torch.float32, device=x.device).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(2, 3)

        grad_x = F.conv2d(x, sobel_x, padding=1, groups=1)
        grad_y = F.conv2d(x, sobel_y, padding=1, groups=1)
        return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)

    # Apply to grayscale (convert to 1 channel first)
    pred_gray = 0.2989 * pred[:, 0:1] + 0.5870 * pred[:, 1:2] + 0.1140 * pred[:, 2:3]
    target_gray = 0.2989 * target[:, 0:1] + 0.5870 * target[:, 1:2] + 0.1140 * target[:, 2:3]

    edge_pred = sobel(pred_gray)
    edge_target = sobel(target_gray)

    return F.l1_loss(edge_pred, edge_target)

class HaarWaveletLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
        # Haar filters
        ll = torch.tensor([[1., 1.],
                           [1., 1.]]) / 2.0
        lh = torch.tensor([[-1., -1.],
                           [ 1.,  1.]]) / 2.0

        hl = torch.tensor([[-1.,  1.],
                           [-1.,  1.]]) / 2.0

        hh = torch.tensor([[ 1., -1.],
                           [-1.,  1.]]) / 2.0

        filters = torch.stack([ll, lh, hl, hh], dim=0)
        self.register_buffer('filters', filters.unsqueeze(1))

    def dwt(self, x):
        """
        x: [B, C, H, W]
        return: [B, 4*C, H/2, W/2]
        """

        B, C, H, W = x.shape
        filters = self.filters.repeat(C, 1, 1, 1)
        out = F.conv2d(
            x,
            filters,
            stride=2,
            groups=C
        )
        return out
    def forward(self, pred, target):
        pred_w = self.dwt(pred)
        target_w = self.dwt(target)

        loss = F.l1_loss(pred_w, target_w, reduction=self.reduction)

        return loss

class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.eps * self.eps)
        return loss.mean()