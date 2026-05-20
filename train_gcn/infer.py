
import os, sys, argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.insert(0, os.path.dirname(__file__))
from dataset import build_adjacency, NUM_JOINTS, MEDIAPIPE_EDGES
from gcn     import PoseGCN, PoseGCNDeep, PoseGCNLight, mpjpe, per_joint_mpjpe

JOINT_NAMES = [
    'Nose','L.Eye.In','L.Eye','L.Eye.Out','R.Eye.In','R.Eye',
    'R.Eye.Out','L.Ear','R.Ear','Mouth.L','Mouth.R',
    'L.Shldr','R.Shldr','L.Elbow','R.Elbow',
    'L.Wrist','R.Wrist','L.Pinky','R.Pinky',
    'L.Index','R.Index','L.Thumb','R.Thumb',
    'L.Hip','R.Hip','L.Knee','R.Knee',
    'L.Ankle','R.Ankle','L.Heel','R.Heel',
    'L.Foot','R.Foot'
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model',  default='deep', choices=['light', 'base', 'deep'])
    p.add_argument('--csv',    default='pose_43_coords.csv',
                   help='Path to input CSV (same format as pose_43_coords.csv)')
    p.add_argument('--gt_csv', default='pose_3d_coords.csv',
                   help='Optional: path to ground-truth 3D CSV for MPJPE calc')
    p.add_argument('--n_vis',  type=int, default=4,
                   help='Number of sample frames to visualise')
    p.add_argument('--xy_only', action='store_true')
    return p.parse_args()


def load_input(csv_path: str, use_xy_only: bool = False):
    """Read a pose_43_coords.csv and return normalised (N,33,2or3) array."""
    df = pd.read_csv(csv_path)
    x_cols = [f'mp_{i}_x' for i in range(NUM_JOINTS)]
    y_cols = [f'mp_{i}_y' for i in range(NUM_JOINTS)]
    z_cols = [f'mp_{i}_z' for i in range(NUM_JOINTS)]

    arr = np.stack([
        df[x_cols].values,
        df[y_cols].values,
        df[z_cols].values,
    ], axis=2).astype(np.float32)             # (N, 33, 3)

    root = arr[:, 0:1, :]
    arr  = arr - root                          # root-relative

    if use_xy_only:
        arr = arr[:, :, :2]
    return arr, root


def load_gt(csv_path: str):
    """Load ground-truth 3D if available."""
    df = pd.read_csv(csv_path)
    px = [f'p{i}_x' for i in range(NUM_JOINTS)]
    py = [f'p{i}_y' for i in range(NUM_JOINTS)]
    pz = [f'p{i}_z' for i in range(NUM_JOINTS)]
    arr = np.stack([df[px].values, df[py].values, df[pz].values],
                   axis=2).astype(np.float32)
    root = arr[:, 0:1, :]
    return arr - root


def build_model(name: str, in_ch: int):
    models = {
        'light': PoseGCNLight(in_ch, hidden=64),
        'base' : PoseGCN    (in_ch, hidden=128),
        'deep' : PoseGCNDeep(in_ch, hidden=128),
    }
    return models[name]


def draw_skeleton_3d(ax, joints, edges, color, alpha=0.9):
    """Draw 3D skeleton on given axis."""
    ax.scatter(joints[:, 0], joints[:, 2], joints[:, 1],
               c=color, s=20, alpha=alpha, depthshade=True)
    for i, j in edges:
        ax.plot([joints[i,0], joints[j,0]],
                [joints[i,2], joints[j,2]],
                [joints[i,1], joints[j,1]],
                c=color, lw=1.5, alpha=alpha)


def visualise(preds, gts, frame_ids, out_path):
    """Side-by-side 3D skeleton: GT (blue) vs Predicted (red)."""
    n = len(frame_ids)
    has_gt = gts is not None
    cols   = 2 if has_gt else 1
    fig    = plt.figure(figsize=(cols * 4 * n // 2, 8))
    fig.suptitle('3D Pose: Ground-Truth (blue) vs GCN Prediction (red)',
                 fontweight='bold', fontsize=12)

    for k, fid in enumerate(frame_ids):
        pred = preds[fid]   # (33, 3)
        # Predicted
        ax = fig.add_subplot(2, n, k + 1, projection='3d')
        draw_skeleton_3d(ax, pred, MEDIAPIPE_EDGES, '#F44336')
        ax.set_title(f'Frame {fid}\nPredicted', fontsize=9)
        ax.set_xlabel('X'); ax.set_ylabel('Z'); ax.set_zlabel('Y')

        if has_gt:
            gt = gts[fid]
            ax2 = fig.add_subplot(2, n, n + k + 1, projection='3d')
            draw_skeleton_3d(ax2, gt, MEDIAPIPE_EDGES, '#2196F3')
            err = np.linalg.norm(pred - gt, axis=1).mean() * 1000
            ax2.set_title(f'Frame {fid}\nGT  (err={err:.1f}mm)', fontsize=9)
            ax2.set_xlabel('X'); ax2.set_ylabel('Z'); ax2.set_zlabel('Y')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Skeleton visualisation saved: {out_path}')


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load input ──────────────────────────────────────────────────
    print(f'\nLoading input: {args.csv}')
    X, root = load_input(args.csv, args.xy_only)
    in_ch   = X.shape[-1]
    print(f'  Frames: {len(X)}  |  in_channels: {in_ch}')

    # ── Load ground truth (optional) ────────────────────────────────
    gts = None
    if os.path.exists(args.gt_csv):
        gts = load_gt(args.gt_csv)
        print(f'Ground-truth loaded: {args.gt_csv}')
    else:
        print('No ground-truth CSV found — MPJPE will not be calculated.')

    # ── Load model ──────────────────────────────────────────────────
    ckpt_path = f'results/checkpoints/best_{args.model}.pth'
    if not os.path.exists(ckpt_path):
        print(f'\nERROR: checkpoint not found: {ckpt_path}')
        print('Run training first:  python train.py')
        return

    model = build_model(args.model, in_ch).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['state'])
    model.eval()
    print(f'Loaded {args.model} model  (val MPJPE={ckpt["val_mpjpe"]:.2f}mm)')

    A = torch.from_numpy(build_adjacency()).to(device)
    os.makedirs('results/predictions', exist_ok=True)
    os.makedirs('results/plots', exist_ok=True)

    # ── Run inference ───────────────────────────────────────────────
    X_t = torch.from_numpy(X).to(device)
    with torch.no_grad():
        # batch to avoid OOM on large files
        preds_list = []
        bs = 64
        for i in range(0, len(X_t), bs):
            preds_list.append(model(X_t[i:i+bs], A).cpu())
        preds = torch.cat(preds_list).numpy()   # (N, 33, 3)

    print(f'\nPredictions shape: {preds.shape}')

    # ── Metrics ─────────────────────────────────────────────────────
    if gts is not None:
        N  = min(len(preds), len(gts))
        pt = torch.from_numpy(preds[:N])
        gt = torch.from_numpy(gts[:N])
        m  = mpjpe(pt, gt).item()
        pj = per_joint_mpjpe(pt, gt).numpy()

        print(f'\nMPJPE         : {m:.2f} mm')
        print(f'Worst joint   : {JOINT_NAMES[pj.argmax()]}  ({pj.max():.1f} mm)')
        print(f'Best  joint   : {JOINT_NAMES[pj.argmin()]}  ({pj.min():.1f} mm)')

        # Per-joint bar plot
        fig, ax = plt.subplots(figsize=(15, 4))
        ax.bar(range(NUM_JOINTS), pj, color='#2196F3', alpha=.85, edgecolor='white')
        ax.set_xticks(range(NUM_JOINTS))
        ax.set_xticklabels(JOINT_NAMES, rotation=55, ha='right', fontsize=8)
        ax.axhline(m, color='red', ls='--', label=f'Mean {m:.1f}mm')
        ax.set_ylabel('MPJPE (mm)'); ax.set_title('Per-Joint Error on Input File')
        ax.legend(); ax.grid(axis='y', alpha=.3)
        plt.tight_layout()
        plt.savefig('results/plots/infer_per_joint.png', dpi=150, bbox_inches='tight')
        plt.close()
        print('Per-joint plot: results/plots/infer_per_joint.png')

    # ── Save predictions CSV ─────────────────────────────────────────
    rows = []
    for i, p in enumerate(preds):
        row = {'frame': i}
        for j in range(NUM_JOINTS):
            row[f'{JOINT_NAMES[j]}_x'] = round(float(p[j,0]), 6)
            row[f'{JOINT_NAMES[j]}_y'] = round(float(p[j,1]), 6)
            row[f'{JOINT_NAMES[j]}_z'] = round(float(p[j,2]), 6)
        rows.append(row)
    out_csv = f'results/predictions/infer_{args.model}.csv'
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f'Predictions CSV : {out_csv}')

    # ── Visualise a few frames ────────────────────────────────────────
    n_vis    = min(args.n_vis, len(preds))
    frame_ids = np.linspace(0, len(preds)-1, n_vis, dtype=int).tolist()
    vis_out  = f'results/plots/infer_skeletons_{args.model}.png'
    visualise(preds, gts, frame_ids, vis_out)

    print('\nInference complete.')


if __name__ == '__main__':
    main()