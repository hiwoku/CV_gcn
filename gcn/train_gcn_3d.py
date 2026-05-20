"""
=====================================================================
  train_gcn_3d.py  ←  ЗАПУСКАТЬ ЭТОТ ФАЙЛ
  Обучение GCN на Human3.6M для 3D Pose Estimation

  Команды:
    python train_gcn_3d.py                    # обучение с нуля
    python train_gcn_3d.py --model deep       # глубокая версия
    python train_gcn_3d.py --epochs 200       # больше эпох
    python train_gcn_3d.py --eval best.pth    # только оценка
=====================================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Добавляем текущую папку в путь
sys.path.insert(0, os.path.dirname(__file__))

from models.gcn_pose3d  import PoseGCN, PoseGCN_Deep, mpjpe
from utils.h36m_dataset import Human36MDataset, build_adjacency_matrix, normalize_adjacency

# ─── Константы ────────────────────────────────────────────────────
CHECKPOINT_DIR = "results/checkpoints"
PLOTS_DIR      = "results/plots"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ─── Парсер аргументов ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="GCN 3D Pose Estimation | Human3.6M")
    p.add_argument('--model',    default='base', choices=['base', 'deep'],
                   help='Тип модели: base (130K param) или deep (500K param)')
    p.add_argument('--epochs',   type=int, default=100)
    p.add_argument('--batch',    type=int, default=128)
    p.add_argument('--lr',       type=float, default=1e-3)
    p.add_argument('--dropout',  type=float, default=0.25)
    p.add_argument('--hidden',   type=int, default=128,
                   help='Размер скрытого слоя GCN')
    p.add_argument('--eval',     default=None,
                   help='Путь к .pth файлу для evaluation без обучения')
    p.add_argument('--data-path', default='data/data_3d_h36m.npz',
                   help='Путь к 3D файлу H36M (.npz)')
    p.add_argument('--data-2d-path', default='data/data_2d_h36m_gt.npz',
                   help='Путь к 2D файлу H36M (.npz)')
    p.add_argument('--generate-synthetic', action='store_true',
                   help='Сгенерировать синтетический датасет, если файлы не найдены')
    p.add_argument('--no_cuda',  action='store_true')
    return p.parse_args()


# ─── Один шаг обучения ─────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, adj, device):
    model.train()
    total_loss = 0.0
    total_mpjpe = 0.0
    n_batches = 0

    for pose_2d, pose_3d, _ in loader:
        pose_2d = pose_2d.to(device)   # (B, 17, 2)
        pose_3d = pose_3d.to(device)   # (B, 17, 3)

        optimizer.zero_grad()

        pred_3d = model(pose_2d, adj)  # (B, 17, 3)

        loss = criterion(pred_3d, pose_3d)
        loss.backward()

        # Gradient clipping — предотвращает взрывные градиенты
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss  += loss.item()
        total_mpjpe += mpjpe(pred_3d.detach(), pose_3d.detach()).item()
        n_batches   += 1

    return total_loss / n_batches, total_mpjpe / n_batches


# ─── Оценка на тестовой выборке ────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, criterion, adj, device):
    model.eval()
    total_loss  = 0.0
    total_mpjpe = 0.0
    n_batches   = 0

    for pose_2d, pose_3d, _ in loader:
        pose_2d = pose_2d.to(device)
        pose_3d = pose_3d.to(device)

        pred_3d = model(pose_2d, adj)

        loss = criterion(pred_3d, pose_3d)
        total_loss  += loss.item()
        total_mpjpe += mpjpe(pred_3d, pose_3d).item()
        n_batches   += 1

    return total_loss / n_batches, total_mpjpe / n_batches


# ─── Сохранение графиков ───────────────────────────────────────────
def save_plots(train_mpjpe, test_mpjpe, train_loss, test_loss, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(train_mpjpe) + 1)

    # MPJPE кривые
    ax1.plot(epochs, train_mpjpe, 'b-',  label='Train MPJPE', linewidth=2)
    ax1.plot(epochs, test_mpjpe,  'r-',  label='Test MPJPE',  linewidth=2)
    ax1.axhline(y=60, color='g', linestyle='--', alpha=0.6, label='Цель: 60мм')
    ax1.set_xlabel('Эпоха')
    ax1.set_ylabel('MPJPE (мм)')
    ax1.set_title(f'Ошибка позы | {model_name}')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Loss кривые
    ax2.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2)
    ax2.plot(epochs, test_loss,  'r-', label='Test Loss',  linewidth=2)
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('MSE Loss')
    ax2.set_title(f'Функция потерь | {model_name}')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = f"{PLOTS_DIR}/training_{model_name}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"График сохранён: {path}")


# ─── Визуализация поз ──────────────────────────────────────────────
def visualize_prediction(model, dataset, adj, device, n_samples=3):
    """Рисует сравнение GT vs предсказание для нескольких поз."""
    from utils.h36m_dataset import H36M_EDGES

    model.eval()
    fig = plt.figure(figsize=(5 * n_samples, 8))

    indices = np.random.choice(len(dataset), n_samples, replace=False)

    with torch.no_grad():
        for col, idx in enumerate(indices):
            pose_2d, pose_3d_gt, _ = dataset[idx]
            pose_2d_in = pose_2d.unsqueeze(0).to(device)
            pred = model(pose_2d_in, adj).squeeze(0).cpu().numpy()
            gt   = pose_3d_gt.numpy()

            # Ground Truth
            ax = fig.add_subplot(2, n_samples, col + 1, projection='3d')
            for (i, j) in H36M_EDGES:
                ax.plot([gt[i,0], gt[j,0]],
                        [gt[i,1], gt[j,1]],
                        [gt[i,2], gt[j,2]], 'b-', linewidth=1.5)
            ax.scatter(gt[:,0], gt[:,1], gt[:,2], c='blue', s=20)
            ax.set_title(f'GT #{idx}', fontsize=10)
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

            # Предсказание GCN
            ax2 = fig.add_subplot(2, n_samples, n_samples + col + 1, projection='3d')
            for (i, j) in H36M_EDGES:
                ax2.plot([pred[i,0], pred[j,0]],
                         [pred[i,1], pred[j,1]],
                         [pred[i,2], pred[j,2]], 'r-', linewidth=1.5)
            ax2.scatter(pred[:,0], pred[:,1], pred[:,2], c='red', s=20)
            error = np.sqrt(((pred - gt)**2).sum(axis=1)).mean() * 1000
            ax2.set_title(f'GCN | err={error:.1f}мм', fontsize=10)
            ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')

    plt.suptitle('Ground Truth (синий) vs GCN предсказание (красный)', fontsize=13)
    plt.tight_layout()
    path = f"{PLOTS_DIR}/pose_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Визуализация сохранена: {path}")


# ══════════════════════════════════════════════════════════════════
#  ГЛАВНАЯ ФУНКЦИЯ
# ══════════════════════════════════════════════════════════════════
def main():
    args   = parse_args()
    device = torch.device(
        'cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu'
    )
    print("=" * 60)
    print(f"  GCN 3D Pose Estimation | Human3.6M")
    print(f"  Устройство: {device}")
    print(f"  Модель: {args.model}")
    print("=" * 60)

    # ── Матрица смежности (строим один раз) ──────────────────────
    A_np  = normalize_adjacency(build_adjacency_matrix())
    adj   = torch.FloatTensor(A_np).to(device)

    # ── Датасет ───────────────────────────────────────────────────
    print("\nЗагружаем данные...")
    train_ds = Human36MDataset(
        split='train',
        data_path=args.data_path,
        data_2d_path=args.data_2d_path,
        auto_generate=args.generate_synthetic
    )
    test_ds  = Human36MDataset(
        split='test',
        data_path=args.data_path,
        data_2d_path=args.data_2d_path,
        auto_generate=args.generate_synthetic
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch,
        shuffle=True, num_workers=2, pin_memory=(device.type == 'cuda'),
        drop_last=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch,
        shuffle=False, num_workers=2, pin_memory=(device.type == 'cuda')
    )

    # ── Модель ────────────────────────────────────────────────────
    if args.model == 'deep':
        model = PoseGCN_Deep(hidden=args.hidden, dropout=args.dropout).to(device)
    else:
        model = PoseGCN(hidden=args.hidden, dropout=args.dropout).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nМодель: {args.model}")
    print(f"Параметров: {n_params:,}")
    print(f"Слои: {[n for n, _ in model.named_modules() if 'gc' in n]}")

    # ── Только оценка ─────────────────────────────────────────────
    if args.eval:
        print(f"\nЗагружаем веса: {args.eval}")
        state = torch.load(args.eval, map_location=device)
        model.load_state_dict(state['model'])
        _, test_mpjpe = evaluate(model, test_loader, nn.MSELoss(), adj, device)
        print(f"Test MPJPE: {test_mpjpe:.2f} мм")
        visualize_prediction(model, test_ds, adj, device)
        return

    # ── Оптимизатор и планировщик ─────────────────────────────────
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[args.epochs * 6 // 10, args.epochs * 8 // 10],
        gamma=0.1
    )
    criterion = nn.MSELoss()

    # ── Цикл обучения ─────────────────────────────────────────────
    print(f"\nНачинаем обучение: {args.epochs} эпох")
    print(f"Train: {len(train_ds):,} кадров | Test: {len(test_ds):,} кадров")
    print("-" * 60)

    best_mpjpe      = float('inf')
    history = {
        'train_loss': [], 'test_loss': [],
        'train_mpjpe': [], 'test_mpjpe': []
    }

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        tr_loss, tr_mpjpe = train_epoch(
            model, train_loader, optimizer, criterion, adj, device
        )
        te_loss, te_mpjpe = evaluate(
            model, test_loader, criterion, adj, device
        )
        scheduler.step()

        history['train_loss'].append(tr_loss)
        history['test_loss'].append(te_loss)
        history['train_mpjpe'].append(tr_mpjpe)
        history['test_mpjpe'].append(te_mpjpe)

        elapsed = time.time() - t0

        # Логирование каждые 5 эпох
        if epoch % 5 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]['lr']
            print(
                f"Эпоха {epoch:3d}/{args.epochs} | "
                f"Train MPJPE: {tr_mpjpe:6.1f}мм | "
                f"Test MPJPE: {te_mpjpe:6.1f}мм | "
                f"LR: {lr_now:.2e} | "
                f"{elapsed:.1f}с"
            )

        # Сохраняем лучшую модель
        if te_mpjpe < best_mpjpe:
            best_mpjpe = te_mpjpe
            ckpt_path  = f"{CHECKPOINT_DIR}/best_{args.model}.pth"
            torch.save({
                'epoch'     : epoch,
                'model'     : model.state_dict(),
                'optimizer' : optimizer.state_dict(),
                'mpjpe'     : best_mpjpe,
                'args'      : vars(args),
            }, ckpt_path)

    # ── Финальные результаты ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ИТОГИ ОБУЧЕНИЯ")
    print("=" * 60)
    print(f"Лучший Test MPJPE: {best_mpjpe:.2f} мм")
    print(f"Финальный Train MPJPE: {history['train_mpjpe'][-1]:.2f} мм")
    print(f"Модель сохранена: {CHECKPOINT_DIR}/best_{args.model}.pth")

    # ── Сохраняем графики и визуализацию ─────────────────────────
    save_plots(
        history['train_mpjpe'], history['test_mpjpe'],
        history['train_loss'],  history['test_loss'],
        args.model
    )
    visualize_prediction(model, test_ds, adj, device)

    # ── Сохраняем CSV с историей ──────────────────────────────────
    import pandas as pd
    df = pd.DataFrame(history)
    df.to_csv(f"results/training_history_{args.model}.csv", index=False)
    print(f"История: results/training_history_{args.model}.csv")

    print("\nГотово!")


if __name__ == '__main__':
    main()
