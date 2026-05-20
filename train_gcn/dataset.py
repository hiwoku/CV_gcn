
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ── MediaPipe 33-joint skeleton edges (anatomical connections) ─────
MEDIAPIPE_EDGES = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Upper body
    (11, 12),                        # shoulders
    (11, 13), (13, 15),              # left arm
    (12, 14), (14, 16),              # right arm
    (15, 17), (15, 19), (15, 21),    # left hand
    (16, 18), (16, 20), (16, 22),    # right hand
    # Torso
    (11, 23), (12, 24),
    (23, 24),
    # Legs
    (23, 25), (25, 27), (27, 29), (27, 31),   # left leg
    (24, 26), (26, 28), (28, 30), (28, 32),   # right leg
]

NUM_JOINTS = 33


def build_adjacency(num_joints=NUM_JOINTS, edges=MEDIAPIPE_EDGES):
    """Build normalized adjacency matrix for GCN (with self-loops)."""
    A = np.zeros((num_joints, num_joints), dtype=np.float32)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    np.fill_diagonal(A, 1.0)
    # Symmetric normalization D^{-1/2} A D^{-1/2}
    d = A.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(d + 1e-8))
    return (d_inv_sqrt @ A @ d_inv_sqrt).astype(np.float32)


class PoseDataset(Dataset):
    """
    Loads your real MediaPipe + 3D triangulated data.

    INPUT  (X): 33 MediaPipe joints × 3 coords  → shape (33, 3)
    TARGET (Y): 33 3D joints       × 3 coords  → shape (33, 3)

    Both are root-normalised (joint 0 / nose subtracted as origin).
    """

    def __init__(self, csv_2d: str, csv_3d: str,
                 split: str = 'train',
                 train_ratio: float = 0.75,
                 val_ratio: float = 0.10,
                 use_xy_only: bool = False,
                 seed: int = 42):
        """
        split        : 'train', 'val', or 'test'
        train_ratio  : fraction of frames for training
        val_ratio    : fraction for validation (rest = test)
        use_xy_only  : if True, use only x,y per joint (drops z from input)
        """
        super().__init__()
        self.use_xy_only = use_xy_only

        # ── Load CSVs ────────────────────────────────────────────
        df2d = pd.read_csv(csv_2d)
        df3d = pd.read_csv(csv_3d)
        assert len(df2d) == len(df3d), "Frame count mismatch!"

        # ── Extract 33-joint arrays ───────────────────────────────
        # INPUT: MediaPipe joints 0-32
        x_cols = [f'mp_{i}_x' for i in range(NUM_JOINTS)]
        y_cols = [f'mp_{i}_y' for i in range(NUM_JOINTS)]
        z_cols = [f'mp_{i}_z' for i in range(NUM_JOINTS)]

        poses_2d = np.stack([
            df2d[x_cols].values,
            df2d[y_cols].values,
            df2d[z_cols].values,
        ], axis=2).astype(np.float32)  # (N, 33, 3)

        # TARGET: 3D points p0-p32
        px_cols = [f'p{i}_x' for i in range(NUM_JOINTS)]
        py_cols = [f'p{i}_y' for i in range(NUM_JOINTS)]
        pz_cols = [f'p{i}_z' for i in range(NUM_JOINTS)]

        poses_3d = np.stack([
            df3d[px_cols].values,
            df3d[py_cols].values,
            df3d[pz_cols].values,
        ], axis=2).astype(np.float32)  # (N, 33, 3)

        # ── Root-relative normalisation (subtract joint 0) ────────
        root_2d = poses_2d[:, 0:1, :]   # (N, 1, 3)
        root_3d = poses_3d[:, 0:1, :]

        poses_2d = poses_2d - root_2d
        poses_3d = poses_3d - root_3d

        # ── Optionally drop z from input (pure 2D) ────────────────
        if use_xy_only:
            poses_2d = poses_2d[:, :, :2]  # (N, 33, 2)

        # ── Train / Val / Test split ──────────────────────────────
        N = len(poses_2d)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(N)

        n_train = int(N * train_ratio)
        n_val   = int(N * val_ratio)

        splits = {
            'train': idx[:n_train],
            'val':   idx[n_train:n_train + n_val],
            'test':  idx[n_train + n_val:],
        }

        sel = splits[split]
        self.X = poses_2d[sel]   # input
        self.Y = poses_3d[sel]   # target
        self.split = split

        print(f"[{split.upper():5s}] frames={len(self.X):4d} | "
              f"X:{self.X.shape} → Y:{self.Y.shape}")

    @property
    def in_channels(self):
        return self.X.shape[-1]   # 2 or 3

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.X[idx]),   # (33, 2or3)
                torch.from_numpy(self.Y[idx]))   # (33, 3)


def get_loaders(csv_2d: str, csv_3d: str,
                batch_size: int = 32,
                use_xy_only: bool = False):
    """Returns train, val, test DataLoaders."""
    kw = dict(csv_2d=csv_2d, csv_3d=csv_3d, use_xy_only=use_xy_only)
    train_ds = PoseDataset(**kw, split='train')
    val_ds   = PoseDataset(**kw, split='val')
    test_ds  = PoseDataset(**kw, split='test')

    make = lambda ds, shuf: DataLoader(
        ds, batch_size=batch_size, shuffle=shuf,
        num_workers=0, pin_memory=False, drop_last=False
    )
    return make(train_ds, True), make(val_ds, False), make(test_ds, False), train_ds.in_channels