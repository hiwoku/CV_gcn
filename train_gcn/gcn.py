
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GraphConv(nn.Module):
    """Single GCN layer: H' = σ(A · H · W + b)"""

    def __init__(self, in_f: int, out_f: int, bias: bool = True):
        super().__init__()
        self.W = nn.Parameter(torch.empty(in_f, out_f))
        self.b = nn.Parameter(torch.zeros(out_f)) if bias else None
        nn.init.kaiming_uniform_(self.W, nonlinearity='relu')

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        x : (B, J, in_f)
        A : (J, J)  normalised adjacency
        """
        h = x @ self.W           # (B, J, out_f)
        h = A @ h                 # aggregate from neighbours
        if self.b is not None:
            h = h + self.b
        return h


# ─────────────────────────────────────────────────────────────────
class PoseGCN(nn.Module):
    """
    Baseline 3-layer GCN.
    2D (or 3D) MediaPipe → 3D triangulated poses.
    ~130 K parameters.
    """

    def __init__(self, in_ch: int = 3, hidden: int = 128,
                 num_joints: int = 33, dropout: float = 0.25):
        super().__init__()
        J = num_joints
        self.gc1 = GraphConv(in_ch,  hidden)
        self.gc2 = GraphConv(hidden, hidden)
        self.gc3 = GraphConv(hidden, 3)          # output: 3D coords

        self.bn1 = nn.BatchNorm1d(J * hidden)
        self.bn2 = nn.BatchNorm1d(J * hidden)
        self.drop = nn.Dropout(dropout)
        self.J = J

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        B, J, _ = x.shape

        x = self.gc1(x, A)
        x = self.bn1(x.reshape(B, -1)).reshape(B, J, -1)
        x = F.relu(x);  x = self.drop(x)

        x = self.gc2(x, A)
        x = self.bn2(x.reshape(B, -1)).reshape(B, J, -1)
        x = F.relu(x);  x = self.drop(x)

        x = self.gc3(x, A)          # (B, J, 3)
        return x


# ─────────────────────────────────────────────────────────────────
class PoseGCNDeep(nn.Module):
    """
    Deep GCN with residual connections.
    Better on small datasets — residuals prevent degradation.
    ~420 K parameters.
    """

    def __init__(self, in_ch: int = 3, hidden: int = 128,
                 num_joints: int = 33, num_res: int = 4,
                 dropout: float = 0.25):
        super().__init__()
        J = num_joints
        self.input_proj = GraphConv(in_ch, hidden)
        self.input_bn   = nn.BatchNorm1d(J * hidden)

        self.res_layers = nn.ModuleList(
            [GraphConv(hidden, hidden) for _ in range(num_res)]
        )
        self.res_bns = nn.ModuleList(
            [nn.BatchNorm1d(J * hidden) for _ in range(num_res)]
        )
        self.output_proj = GraphConv(hidden, 3)
        self.drop = nn.Dropout(dropout)
        self.J = J

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        B, J, _ = x.shape

        x = self.input_proj(x, A)
        x = self.input_bn(x.reshape(B, -1)).reshape(B, J, -1)
        x = F.relu(x);  x = self.drop(x)

        for gc, bn in zip(self.res_layers, self.res_bns):
            res = x
            x   = gc(x, A)
            x   = bn(x.reshape(B, -1)).reshape(B, J, -1)
            x   = F.relu(x + res)     # residual connection
            x   = self.drop(x)

        return self.output_proj(x, A)  # (B, J, 3)


# ─────────────────────────────────────────────────────────────────
class PoseGCNLight(nn.Module):
    """
    Lightweight 2-layer GCN — fast training on small data.
    ~30 K parameters.
    """

    def __init__(self, in_ch: int = 3, hidden: int = 64,
                 num_joints: int = 33, dropout: float = 0.2):
        super().__init__()
        J = num_joints
        self.gc1 = GraphConv(in_ch, hidden)
        self.gc2 = GraphConv(hidden, 3)
        self.bn1 = nn.BatchNorm1d(J * hidden)
        self.drop = nn.Dropout(dropout)
        self.J = J

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        B, J, _ = x.shape
        x = self.gc1(x, A)
        x = self.bn1(x.reshape(B, -1)).reshape(B, J, -1)
        x = F.relu(x);  x = self.drop(x)
        return self.gc2(x, A)


# ─────────────────────────────────────────────────────────────────
#  METRICS
# ─────────────────────────────────────────────────────────────────
def mpjpe(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Mean Per Joint Position Error in mm. pred,gt: (B,J,3)"""
    return torch.norm(pred - gt, dim=-1).mean() * 1000.0


def per_joint_mpjpe(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-joint MPJPE in mm. Returns (J,) tensor."""
    return torch.norm(pred - gt, dim=-1).mean(dim=0) * 1000.0


def pampjpe(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Procrustes-aligned MPJPE (PA-MPJPE) in mm."""
    pred_np = pred.detach().cpu().numpy()
    gt_np   = gt.detach().cpu().numpy()
    errors  = []
    for p, g in zip(pred_np, gt_np):
        pc = p - p.mean(0);  gc = g - g.mean(0)
        ps = np.linalg.norm(pc) + 1e-8
        gs = np.linalg.norm(gc) + 1e-8
        pc /= ps;  gc /= gs
        U, _, Vt = np.linalg.svd(gc.T @ pc)
        R = U @ Vt
        aligned = (pc @ R.T) * gs + g.mean(0)
        errors.append(np.linalg.norm(aligned - g, axis=1).mean())
    return float(np.mean(errors)) * 1000.0