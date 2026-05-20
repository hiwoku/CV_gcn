"""
=====================================================================
  models/gcn_pose3d.py
  GCN модели для 3D Human Pose Estimation
  Используем на датасете Human3.6M
=====================================================================

  Задача: 2D keypoints (x,y) → 3D позы (x,y,z)
  Это называется "2D-to-3D lifting" через граф скелета.

  Модели в файле:
  1. SemGCNLayer   — один слой Semantic GCN
  2. PoseGCN       — полная модель (наша основная)
  3. PoseGCN_Deep  — глубокая версия с residual connections

  Метрика: MPJPE (Mean Per Joint Position Error) в миллиметрах
  Цель: MPJPE < 60mm на тестовой выборке H36M
=====================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GraphConvolution(nn.Module):
    """
    Стандартный слой GCN (Kipf & Welling, 2017).
    H' = σ(A_norm · H · W)

    Где:
      A_norm = нормализованная матрица смежности (17×17)
      H      = признаки узлов (batch × 17 × in_features)
      W      = обучаемая матрица весов (in_features × out_features)
    """
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(
            torch.FloatTensor(in_features, out_features)
        )
        self.bias = nn.Parameter(
            torch.FloatTensor(out_features)
        ) if bias else None
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        """
        x   : (batch, num_joints, in_features)
        adj : (num_joints, num_joints) — матрица смежности
        """
        # Линейное преобразование признаков
        support = torch.matmul(x, self.weight)          # (B, J, out_f)

        # Агрегация от соседей через матрицу смежности
        output  = torch.matmul(adj, support)             # (B, J, out_f)

        if self.bias is not None:
            output = output + self.bias
        return output


class SemGraphConv(nn.Module):
    """
    Semantic Graph Convolution (SemGCN, CVPR 2019).
    Улучшение: learnable channel-wise веса для рёбер.
    Каждое ребро (i→j) имеет свой набор весов — модель учится
    насколько важен каждый канал для каждой связи.
    """
    def __init__(self, in_features, out_features, adj, bias=True):
        super().__init__()
        self.W    = nn.Parameter(torch.FloatTensor(in_features, out_features))
        # Обучаемые веса рёбер: (num_joints × num_joints × out_features)
        self.M    = nn.Parameter(torch.FloatTensor(adj.size(0), adj.size(1), out_features))
        self.adj  = adj  # фиксированная базовая матрица смежности

        self.bias = nn.Parameter(
            torch.FloatTensor(1, 1, out_features)
        ) if bias else None

        nn.init.xavier_uniform_(self.W)
        nn.init.constant_(self.M, 1.0)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        """x: (batch, num_joints, in_features)"""
        h    = torch.matmul(x, self.W)            # (B, J, out_f)
        # Адаптивная матрица смежности: A ⊙ M (channel-wise)
        adj  = self.adj.unsqueeze(-1) * self.M    # (J, J, out_f)
        # Агрегация: для каждого выходного канала своя матрица A
        out  = torch.einsum('bij,jkd->bid', h.permute(0,2,1),
                            adj.permute(1,0,2)).permute(0,2,1)
        if self.bias is not None:
            out = out + self.bias
        return out



class PoseGCN(nn.Module):
    """
    Основная модель: 2D → 3D lifting через граф скелета.

    Архитектура:
      Input: (B, 17, 2)    ← 2D keypoints от MediaPipe/камеры
        ↓ GraphConv → ReLU → Dropout
      Hidden: (B, 17, 128)
        ↓ GraphConv → ReLU → Dropout
      Hidden: (B, 17, 128)
        ↓ GraphConv → ReLU
      Output: (B, 17, 3)   ← предсказанные 3D координаты

    Параметров: ~130K (очень маленькая сеть, быстро учится)
    Целевая метрика: MPJPE < 65mm на H36M
    """

    def __init__(self, in_channels=2, hidden=128, out_channels=3,
                 num_joints=17, dropout=0.25):
        super().__init__()
        self.drop = nn.Dropout(dropout)

        self.gc1 = GraphConvolution(in_channels, hidden)
        self.gc2 = GraphConvolution(hidden, hidden)
        self.gc3 = GraphConvolution(hidden, out_channels)

        self.bn1 = nn.BatchNorm1d(num_joints * hidden)
        self.bn2 = nn.BatchNorm1d(num_joints * hidden)

    def forward(self, x, adj):
        """
        x   : (batch, 17, 2)   — нормализованные 2D keypoints
        adj : (17, 17)         — матрица смежности скелета
        Returns: (batch, 17, 3) — предсказание 3D поз
        """
        B, J, _ = x.shape

        # Слой 1
        x = self.gc1(x, adj)                           # (B, 17, 128)
        x = x.view(B, -1)                              # flatten для BN
        x = self.bn1(x)
        x = x.view(B, J, -1)
        x = F.relu(x)
        x = self.drop(x)

        # Слой 2
        x = self.gc2(x, adj)
        x = x.view(B, -1)
        x = self.bn2(x)
        x = x.view(B, J, -1)
        x = F.relu(x)
        x = self.drop(x)

        # Выходной слой
        x = self.gc3(x, adj)                           # (B, 17, 3)
        return x


class PoseGCN_Deep(nn.Module):
    """
    Глубокая версия с Residual Connections.
    Residual: если слой не улучшает — выход = вход (нет деградации).
    Лучше на сложных позах и нестандартных движениях.

    Параметров: ~500K
    Целевая метрика: MPJPE < 50mm на H36M
    """

    def __init__(self, in_channels=2, hidden=256, out_channels=3,
                 num_joints=17, num_layers=4, dropout=0.25):
        super().__init__()
        self.num_joints = num_joints

        # Входной проекционный слой
        self.input_proj = GraphConvolution(in_channels, hidden)
        self.input_bn   = nn.BatchNorm1d(num_joints * hidden)

        # Стек residual GCN блоков
        self.layers = nn.ModuleList()
        self.bns    = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(GraphConvolution(hidden, hidden))
            self.bns.append(nn.BatchNorm1d(num_joints * hidden))

        # Выходной слой
        self.output_proj = GraphConvolution(hidden, out_channels)

        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj):
        B, J, _ = x.shape

        # Входная проекция
        x = self.input_proj(x, adj)
        x = self.input_bn(x.view(B, -1)).view(B, J, -1)
        x = F.relu(x)
        x = self.drop(x)

        # Residual блоки
        for layer, bn in zip(self.layers, self.bns):
            residual = x
            x = layer(x, adj)
            x = bn(x.view(B, -1)).view(B, J, -1)
            x = F.relu(x)
            x = self.drop(x)
            x = x + residual  # Residual connection!

        # Выход
        x = self.output_proj(x, adj)
        return x



def mpjpe(predicted, target):
    """
    MPJPE — Mean Per Joint Position Error (в мм).
    Основная метрика для 3D pose estimation.

    predicted : (B, 17, 3)
    target    : (B, 17, 3)
    Returns   : scalar — средняя ошибка по всем суставам в мм
    """
    # Расстояние по каждому суставу (Евклидово)
    per_joint_error = torch.norm(predicted - target, dim=-1)  # (B, 17)
    return per_joint_error.mean() * 1000  # конвертируем в мм


def p_mpjpe(predicted, target):
    """
    P-MPJPE — Protocol #2: с Procrustes alignment.
    Убирает ошибку поворота/масштаба — мерит только форму.
    Обычно на 10–20 мм лучше чем MPJPE.
    """
    B, J, _ = predicted.shape
    errors = []

    pred_np = predicted.detach().cpu().numpy()
    targ_np = target.detach().cpu().numpy()

    for i in range(B):
        p = pred_np[i]  # (17, 3)
        t = targ_np[i]

        # Центрирование
        p_c = p - p.mean(axis=0)
        t_c = t - t.mean(axis=0)

        # Масштаб
        p_s = np.linalg.norm(p_c)
        t_s = np.linalg.norm(t_c)
        if p_s > 1e-8:
            p_c = p_c / p_s
        if t_s > 1e-8:
            t_c = t_c / t_s

        # SVD для оптимального вращения
        M = t_c.T @ p_c
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt

        # Применяем трансформацию
        p_aligned = (p_c @ R.T) * t_s + t.mean(axis=0)
        errors.append(np.sqrt(((p_aligned - t) ** 2).sum(axis=1)).mean())

    return np.mean(errors) * 1000


if __name__ == '__main__':
    # Быстрый тест
    from utils.h36m_dataset import build_adjacency_matrix, normalize_adjacency

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")

    A = build_adjacency_matrix()
    A = torch.FloatTensor(normalize_adjacency(A)).to(device)

    # Тест PoseGCN
    model = PoseGCN().to(device)
    x     = torch.randn(8, 17, 2).to(device)
    out   = model(x, A)
    print(f"PoseGCN:      вход {tuple(x.shape)} → выход {tuple(out.shape)}")
    total = sum(p.numel() for p in model.parameters())
    print(f"  Параметров: {total:,}")

    # Тест PoseGCN_Deep
    model_d = PoseGCN_Deep().to(device)
    out_d   = model_d(x, A)
    print(f"PoseGCN_Deep: вход {tuple(x.shape)} → выход {tuple(out_d.shape)}")
    total_d = sum(p.numel() for p in model_d.parameters())
    print(f"  Параметров: {total_d:,}")

    # Тест метрики
    pred = torch.randn(8, 17, 3).to(device)
    tgt  = torch.randn(8, 17, 3).to(device)
    err  = mpjpe(pred, tgt)
    print(f"\nMPJPE (случайные данные): {err:.1f} мм")
    print("Всё работает!")
