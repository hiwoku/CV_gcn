

import os, sys, time, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from dataset import get_loaders, build_adjacency, NUM_JOINTS, MEDIAPIPE_EDGES
from gcn     import PoseGCN, PoseGCNDeep, PoseGCNLight, mpjpe, per_joint_mpjpe, pampjpe

# ── Paths ────────────────────────────────────────────────────────
CSV_2D = 'pose_43_coords.csv'
CSV_3D = 'pose_3d_coords.csv'
CKPT   = 'results/checkpoints'
PLOTS  = 'results/plots'
PRED   = 'results/predictions'

os.makedirs(CKPT, exist_ok=True)
os.makedirs(PLOTS, exist_ok=True)
os.makedirs(PRED, exist_ok=True)


# ── CLI ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model',   default='all',
                   choices=['all', 'light', 'base', 'deep'])
    p.add_argument('--epochs',  type=int,   default=200)
    p.add_argument('--batch',   type=int,   default=32)
    p.add_argument('--lr',      type=float, default=1e-3)
    p.add_argument('--hidden',  type=int,   default=128)
    p.add_argument('--dropout', type=float, default=0.25)
    p.add_argument('--xy_only', action='store_true',
                   help='Use only x,y from MediaPipe (drop pseudo-depth z)')
    p.add_argument('--no_cuda', action='store_true')
    return p.parse_args()


# ── One training epoch ────────────────────────────────────────────
def train_epoch(model, loader, opt, criterion, A, device):
    model.train()
    tot_loss = tot_mpjpe = 0.0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        opt.zero_grad()
        pred = model(X, A)
        loss = criterion(pred, Y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot_loss  += loss.item()
        tot_mpjpe += mpjpe(pred.detach(), Y.detach()).item()
    n = len(loader)
    return tot_loss / n, tot_mpjpe / n


# ── Evaluation ────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, criterion, A, device):
    model.eval()
    tot_loss = tot_mpjpe = 0.0
    all_pred, all_gt = [], []
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        pred = model(X, A)
        tot_loss  += criterion(pred, Y).item()
        tot_mpjpe += mpjpe(pred, Y).item()
        all_pred.append(pred.cpu())
        all_gt.append(Y.cpu())
    n = len(loader)
    preds = torch.cat(all_pred)
    gts   = torch.cat(all_gt)
    pa    = pampjpe(preds, gts)
    pj    = per_joint_mpjpe(preds, gts).numpy()
    return tot_loss / n, tot_mpjpe / n, pa, pj


# ── Save training curve plot ──────────────────────────────────────
def save_curve(hist, name):
    ep = range(1, len(hist['tr_mpjpe']) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle(f'{name} — Training History', fontweight='bold')

    a1.plot(ep, hist['tr_mpjpe'], color='#2196F3', lw=2, label='Train')
    a1.plot(ep, hist['va_mpjpe'], color='#F44336', lw=2, label='Val')
    best_ep = int(np.argmin(hist['va_mpjpe'])) + 1
    best_v  = min(hist['va_mpjpe'])
    a1.axvline(best_ep, color='#4CAF50', ls='--', alpha=.6)
    a1.annotate(f'Best val\n{best_v:.1f} mm\n@ep{best_ep}',
                xy=(best_ep, best_v), xytext=(best_ep + 5, best_v + 3),
                fontsize=8, color='#2E7D32',
                arrowprops=dict(arrowstyle='->', color='#2E7D32'))
    a1.set_xlabel('Epoch'); a1.set_ylabel('MPJPE (mm)')
    a1.set_title('MPJPE'); a1.legend(); a1.grid(alpha=.3)

    a2.plot(ep, hist['tr_loss'], color='#2196F3', lw=2, label='Train')
    a2.plot(ep, hist['va_loss'], color='#F44336', lw=2, label='Val')
    a2.set_xlabel('Epoch'); a2.set_ylabel('MSE Loss')
    a2.set_title('MSE Loss'); a2.legend(); a2.grid(alpha=.3)

    plt.tight_layout()
    plt.savefig(f'{PLOTS}/curve_{name}.png', dpi=150, bbox_inches='tight')
    plt.close()


# ── Per-joint bar chart ────────────────────────────────────────────
JOINT_NAMES = [
    'Nose','L.Eye.In','L.Eye','L.Eye.Out','R.Eye.In','R.Eye',
    'R.Eye.Out','L.Ear','R.Ear','Mouth.L','Mouth.R',
    'L.Shoulder','R.Shoulder','L.Elbow','R.Elbow',
    'L.Wrist','R.Wrist','L.Pinky','R.Pinky',
    'L.Index','R.Index','L.Thumb','R.Thumb',
    'L.Hip','R.Hip','L.Knee','R.Knee',
    'L.Ankle','R.Ankle','L.Heel','R.Heel',
    'L.Foot','R.Foot'
]

def save_per_joint(pj_results: dict):
    """pj_results = {model_name: np.array(33,)}"""
    names = list(pj_results.keys())
    colors = ['#2196F3', '#4CAF50', '#FF9800'][:len(names)]

    fig, ax = plt.subplots(figsize=(16, 5))
    x = np.arange(NUM_JOINTS)
    w = 0.8 / len(names)
    for k, (name, vals) in enumerate(pj_results.items()):
        ax.bar(x + k*w - w*(len(names)-1)/2, vals, w,
               color=colors[k], alpha=0.85, label=name, edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels(JOINT_NAMES, rotation=55, ha='right', fontsize=7.5)
    ax.set_ylabel('MPJPE (mm)')
    ax.set_title('Per-Joint MPJPE on Test Set — All Models', fontweight='bold')
    ax.legend(); ax.grid(axis='y', alpha=.3)
    plt.tight_layout()
    plt.savefig(f'{PLOTS}/per_joint_all.png', dpi=150, bbox_inches='tight')
    plt.close()


def save_comparison_bars(summary: list):
    """summary = list of dicts with keys: name, test_mpjpe, pa_mpjpe, params"""
    names     = [s['name']       for s in summary]
    test_vals = [s['test_mpjpe'] for s in summary]
    pa_vals   = [s['pa_mpjpe']   for s in summary]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Model Comparison on Test Set', fontweight='bold')
    colors = ['#2196F3', '#4CAF50', '#FF9800']

    ax = axes[0]
    bars = ax.bar(names, test_vals, color=colors[:len(names)], alpha=.88, edgecolor='white')
    for bar, v in zip(bars, test_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .3,
                f'{v:.1f}', ha='center', fontsize=11, fontweight='bold')
    ax.set_ylabel('MPJPE (mm)'); ax.set_title('Test MPJPE ↓')
    ax.grid(axis='y', alpha=.3)

    ax = axes[1]
    bars2 = ax.bar(names, pa_vals, color=colors[:len(names)], alpha=.88, edgecolor='white')
    for bar, v in zip(bars2, pa_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .3,
                f'{v:.1f}', ha='center', fontsize=11, fontweight='bold')
    ax.set_ylabel('PA-MPJPE (mm)'); ax.set_title('Test PA-MPJPE ↓')
    ax.grid(axis='y', alpha=.3)

    plt.tight_layout()
    plt.savefig(f'{PLOTS}/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


# ── Train one model ────────────────────────────────────────────────
def train_model(model, name, train_ldr, val_ldr, test_ldr,
                A, device, args):
    criterion = nn.MSELoss()
    opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = dict(tr_loss=[], tr_mpjpe=[], va_loss=[], va_mpjpe=[])
    best_val = float('inf')
    best_path = f'{CKPT}/best_{name}.pth'
    t0 = time.time()

    print(f'\n{"="*55}')
    print(f'  Training: {name}  '
          f'(params={sum(p.numel() for p in model.parameters()):,})')
    print(f'{"="*55}')

    for ep in range(1, args.epochs + 1):
        tr_l, tr_m = train_epoch(model, train_ldr, opt, criterion, A, device)
        va_l, va_m, _, _ = evaluate(model, val_ldr, criterion, A, device)
        sched.step()

        hist['tr_loss'].append(tr_l);   hist['tr_mpjpe'].append(tr_m)
        hist['va_loss'].append(va_l);   hist['va_mpjpe'].append(va_m)

        if va_m < best_val:
            best_val = va_m
            torch.save({'epoch': ep, 'state': model.state_dict(),
                        'val_mpjpe': best_val}, best_path)

        if ep % 20 == 0 or ep == 1:
            print(f'  Ep {ep:3d}/{args.epochs}  '
                  f'train={tr_m:.2f}mm  val={va_m:.2f}mm  '
                  f'lr={sched.get_last_lr()[0]:.2e}')

    elapsed = time.time() - t0

    # Load best weights → test
    model.load_state_dict(torch.load(best_path, map_location=device)['state'])
    te_l, te_m, pa_m, pj = evaluate(model, test_ldr, criterion, A, device)

    print(f'\n  ✓ {name}')
    print(f'    Best Val MPJPE : {best_val:.2f} mm')
    print(f'    Test MPJPE     : {te_m:.2f} mm')
    print(f'    Test PA-MPJPE  : {pa_m:.2f} mm')
    print(f'    Training time  : {elapsed:.0f}s')

    save_curve(hist, name)

    # Save predictions CSV for this model
    save_predictions(model, test_ldr, A, device, name)

    return {
        'name': name,
        'params': sum(p.numel() for p in model.parameters()),
        'best_val_mpjpe': round(best_val, 3),
        'test_mpjpe': round(te_m, 3),
        'pa_mpjpe': round(pa_m, 3),
        'train_sec': round(elapsed, 1),
        'per_joint': pj,
        'history': hist,
    }


# ── Save predictions for inference demo ────────────────────────────
@torch.no_grad()
def save_predictions(model, loader, A, device, name):
    model.eval()
    preds, gts = [], []
    for X, Y in loader:
        p = model(X.to(device), A).cpu().numpy()
        preds.append(p); gts.append(Y.numpy())
    preds = np.concatenate(preds)   # (N_test, 33, 3)
    gts   = np.concatenate(gts)

    rows = []
    for i in range(len(preds)):
        row = {'sample': i}
        for j in range(NUM_JOINTS):
            row[f'pred_j{j}_x'] = preds[i, j, 0]
            row[f'pred_j{j}_y'] = preds[i, j, 1]
            row[f'pred_j{j}_z'] = preds[i, j, 2]
            row[f'gt_j{j}_x']   = gts[i, j, 0]
            row[f'gt_j{j}_y']   = gts[i, j, 1]
            row[f'gt_j{j}_z']   = gts[i, j, 2]
        rows.append(row)
    pd.DataFrame(rows).to_csv(f'{PRED}/predictions_{name}.csv', index=False)
    print(f'    Predictions saved → results/predictions/predictions_{name}.csv')


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available()
                          and not args.no_cuda else 'cpu')
    print(f'Device: {device}')
    print(f'Input mode: {"xy only" if args.xy_only else "xyz (x,y + MediaPipe depth z)"}')

    # ── Data ───────────────────────────────────────────────────────
    train_ldr, val_ldr, test_ldr, in_ch = get_loaders(
        CSV_2D, CSV_3D, batch_size=args.batch, use_xy_only=args.xy_only
    )
    print(f'Input channels per joint: {in_ch}')

    # ── Adjacency matrix (on device) ───────────────────────────────
    A = torch.from_numpy(build_adjacency()).to(device)

    # ── Which models to train ──────────────────────────────────────
    model_map = {
        'light': lambda: PoseGCNLight(in_ch, hidden=64,       dropout=args.dropout),
        'base' : lambda: PoseGCN     (in_ch, hidden=args.hidden, dropout=args.dropout),
        'deep' : lambda: PoseGCNDeep (in_ch, hidden=args.hidden, dropout=args.dropout),
    }
    to_train = (list(model_map.keys()) if args.model == 'all'
                else [args.model])

    # ── Training loop ──────────────────────────────────────────────
    all_results = []
    pj_all = {}

    for mname in to_train:
        model = model_map[mname]().to(device)
        res   = train_model(model, mname, train_ldr, val_ldr, test_ldr,
                            A, device, args)
        pj_all[mname] = res.pop('per_joint')
        all_results.append(res)

    # ── Comparison plots ────────────────────────────────────────────
    if len(all_results) > 1 or True:
        save_per_joint(pj_all)
        save_comparison_bars(all_results)

    # ── Summary table ──────────────────────────────────────────────
    print('\n' + '='*65)
    print('  FINAL RESULTS SUMMARY')
    print('='*65)
    header = f'{"Model":12s} {"Params":>10s} {"BestVal":>10s} {"Test":>10s} {"PA-Test":>10s} {"Time":>8s}'
    print(header)
    print('-'*65)
    for r in all_results:
        print(f"{r['name']:12s} {r['params']:>10,} "
              f"{r['best_val_mpjpe']:>10.2f} "
              f"{r['test_mpjpe']:>10.2f} "
              f"{r['pa_mpjpe']:>10.2f} "
              f"{r['train_sec']:>7.0f}s")

    # Save JSON summary (used by report generator)
    for r in all_results:
        r['per_joint'] = pj_all[r['name']].tolist()
    with open('results/summary.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print('\nSaved: results/summary.json')
    print('Saved: results/plots/')
    print('Saved: results/checkpoints/')
    print('Saved: results/predictions/')
    print('\nDone! Run inference with:  python infer.py --model deep --csv your_new_file.csv')


if __name__ == '__main__':
    main()