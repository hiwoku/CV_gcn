"""
=====================================================================
  utils/h36m_dataset.py
  Загрузчик датасета Human3.6M для обучения GCN
=====================================================================
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset


# ─── Граф скелета Human3.6M (17 точек, как в MediaPipe) ───────────
#
#  Индексы суставов:
#   0=таз, 1=бедро_П, 2=колено_П, 3=лодыжка_П,
#   4=бедро_Л, 5=колено_Л, 6=лодыжка_Л,
#   7=позвоночник, 8=шея, 9=голова, 10=голова_верх,
#   11=плечо_Л, 12=локоть_Л, 13=запястье_Л,
#   14=плечо_П, 15=локоть_П, 16=запястье_П

H36M_JOINTS = [
    "таз", "бедро_П", "колено_П", "лодыжка_П",
    "бедро_Л", "колено_Л", "лодыжка_Л",
    "позвоночник", "шея", "голова", "голова_верх",
    "плечо_Л", "локоть_Л", "запястье_Л",
    "плечо_П", "локоть_П", "запястье_П"
]
NUM_JOINTS = len(H36M_JOINTS)

# Рёбра скелета: (от, до) — анатомические связи
H36M_EDGES = [
    (0, 1), (1, 2), (2, 3),       # правая нога
    (0, 4), (4, 5), (5, 6),       # левая нога
    (0, 7), (7, 8), (8, 9),       # позвоночник → шея → голова
    (9, 10),                       # голова → верх головы
    (8, 11), (11, 12), (12, 13),  # левая рука
    (8, 14), (14, 15), (15, 16),  # правая рука
]

# Матрица смежности (17×17)
def build_adjacency_matrix(num_joints=17, edges=H36M_EDGES, self_loop=True):
    """
    Строит матрицу смежности для GCN.
    self_loop=True → каждый узел связан сам с собой (стандарт GCN).
    """
    A = np.zeros((num_joints, num_joints), dtype=np.float32)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0  # неориентированный граф
    if self_loop:
        np.fill_diagonal(A, 1.0)
    return A


def normalize_adjacency(A):
    """
    Нормализация матрицы смежности: D^(-1/2) * A * D^(-1/2)
    Это стандартная нормализация из статьи Kipf & Welling 2017.
    """
    D = np.diag(A.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D) + 1e-8))
    return D_inv_sqrt @ A @ D_inv_sqrt


def generate_synthetic_skeleton(n_samples=1500, noise=0.03, seed=42):
    rng = np.random.default_rng(seed)
    poses_3d = np.zeros((n_samples, NUM_JOINTS, 3), dtype=np.float32)

    for i in range(n_samples):
        spine_z = rng.uniform(-0.1, 0.1)
        poses_3d[i, 0] = [0.0, 0.0, 0.0]

        poses_3d[i, 1] = [0.10, -0.40, 0.0]
        poses_3d[i, 2] = [0.12, -0.80, 0.0]
        poses_3d[i, 3] = [0.14, -1.15, 0.0]

        poses_3d[i, 4] = [-0.10, -0.40, 0.0]
        poses_3d[i, 5] = [-0.12, -0.80, 0.0]
        poses_3d[i, 6] = [-0.14, -1.15, 0.0]

        poses_3d[i, 7] = [0.0, 0.15, spine_z]
        poses_3d[i, 8] = [0.0, 0.45, spine_z]
        poses_3d[i, 9] = [0.0, 0.65, spine_z]
        poses_3d[i, 10] = [0.0, 0.80, spine_z]

        poses_3d[i, 11] = [-0.18, 0.45, spine_z]
        poses_3d[i, 12] = [-0.40, 0.30, spine_z]
        poses_3d[i, 13] = [-0.55, 0.15, spine_z]

        poses_3d[i, 14] = [0.18, 0.45, spine_z]
        poses_3d[i, 15] = [0.40, 0.30, spine_z]
        poses_3d[i, 16] = [0.55, 0.15, spine_z]

        poses_3d[i] += rng.normal(0, noise, (NUM_JOINTS, 3))

    return poses_3d


def poses_3d_to_2d(poses_3d, focal=1000.0, cx=512.0, cy=512.0, noise_px=2.0, seed=0):
    rng = np.random.default_rng(seed)
    N = poses_3d.shape[0]
    poses_2d = np.zeros((N, NUM_JOINTS, 2), dtype=np.float32)

    for i in range(N):
        for j in range(NUM_JOINTS):
            x, y, z = poses_3d[i, j]
            z_cam = z + 2.5
            if abs(z_cam) < 1e-6:
                z_cam = 1e-6
            poses_2d[i, j, 0] = focal * x / z_cam + cx
            poses_2d[i, j, 1] = focal * y / z_cam + cy

    poses_2d += rng.normal(0, noise_px, poses_2d.shape)
    return poses_2d


def create_synthetic_h36m(data_dir='data', n_train=1000, n_test=250):
    os.makedirs(data_dir, exist_ok=True)
    path_3d = os.path.join(data_dir, 'data_3d_h36m.npz')
    path_2d = os.path.join(data_dir, 'data_2d_h36m_gt.npz')

    if os.path.exists(path_3d) and os.path.exists(path_2d):
        return path_3d, path_2d

    total = n_train + n_test
    poses_3d_all = generate_synthetic_skeleton(total, seed=42)
    poses_2d_all = poses_3d_to_2d(poses_3d_all, noise_px=1.5, seed=42)
    poses_2d_all[:, :, 0] = (poses_2d_all[:, :, 0] - 512.0) / 512.0
    poses_2d_all[:, :, 1] = (poses_2d_all[:, :, 1] - 512.0) / 512.0

    poses_3d_train = poses_3d_all[:n_train]
    poses_3d_test = poses_3d_all[n_train:]
    poses_2d_train = poses_2d_all[:n_train]
    poses_2d_test = poses_2d_all[n_train:]

    np.savez(path_3d, positions_3d=np.array({
        'S1': {'Walking': poses_3d_train},
        'S9': {'Walking': poses_3d_test}
    }, dtype=object))
    np.savez(path_2d, positions_2d=np.array({
        'S1': {'Walking': poses_2d_train},
        'S9': {'Walking': poses_2d_test}
    }, dtype=object))

    return path_3d, path_2d


def ensure_dataset(data_path, data_2d_path, auto_generate=False):
    if os.path.exists(data_path) and os.path.exists(data_2d_path):
        return

    if auto_generate:
        print("\n[INFO] Файлы H36M не найдены, генерируем синтетический датасет...\n")
        create_synthetic_h36m(
            data_dir=os.path.dirname(data_path) or 'data',
            n_train=1000,
            n_test=250
        )
        return

    raise FileNotFoundError(
        f"Файл не найден: {data_path}\n"
        f"Файл не найден: {data_2d_path}\n"
        "Скачайте реальные данные в папку data/ или запустите: python data/download_h36m.py\n"
        "или используйте аргумент --generate-synthetic для тестового запуска."
    )


class Human36MDataset(Dataset):
    """
    Датасет Human3.6M для GCN.

    Задача: 2D keypoints (17×2) → 3D позы (17×3)
    Это задача "lifting" — подъём из 2D в 3D через граф скелета.

    Аргументы:
        data_path  — путь к data_3d_h36m.npz
        data_2d    — путь к data_2d_h36m_gt.npz
        subjects   — список субъектов ('S1', 'S5', ...)
        actions    — список действий (None = все)
        split      — 'train' или 'test'
    """

    # H36M стандарт: субъекты 1,5,6,7,8 = train; 9,11 = test
    TRAIN_SUBJECTS = ['S1', 'S5', 'S6', 'S7', 'S8']
    TEST_SUBJECTS  = ['S9', 'S11']

    # Движения, связанные со спортом / физкультурой
    SPORT_ACTIONS = [
        'Walking', 'WalkingDog', 'WalkTogether',
        'Directions', 'Discussion', 'Eating',
        'Greeting', 'Phoning', 'Posing',
        'Purchases', 'Sitting', 'SittingDown',
        'Smoking', 'TakingPhoto', 'Waiting'
    ]

    def __init__(self, data_path='data/data_3d_h36m.npz',
                 data_2d_path='data/data_2d_h36m_gt.npz',
                 split='train', normalize=True,
                 auto_generate=False):
        super().__init__()

        self.split     = split
        self.normalize = normalize
        self.subjects  = (self.TRAIN_SUBJECTS if split == 'train'
                          else self.TEST_SUBJECTS)

        ensure_dataset(data_path, data_2d_path, auto_generate=auto_generate)

        # Загружаем 3D (ground truth) и 2D (проекции)
        data_3d = np.load(data_path, allow_pickle=True)
        data_2d = np.load(data_2d_path, allow_pickle=True)

        self.poses_3d = []  # целевые 3D позы
        self.poses_2d = []  # входные 2D keypoints

        # Итерируемся по субъектам и действиям
        positions_3d = data_3d['positions_3d'].item()
        positions_2d = data_2d['positions_2d'].item()
        for subj in self.subjects:
            subject_3d = positions_3d.get(subj, {})
            subject_2d = positions_2d.get(subj, {})
            for action in subject_3d:
                poses3d = subject_3d[action]
                poses2d = subject_2d.get(action)
                if poses2d is None:
                    continue

                # Синхронизируем длины (могут различаться на несколько кадров)
                min_len = min(len(poses3d), len(poses2d))
                poses3d = poses3d[:min_len]
                poses2d = poses2d[:min_len]

                self.poses_3d.append(poses3d)
                self.poses_2d.append(poses2d)

        # Конкатенируем все
        self.poses_3d = np.concatenate(self.poses_3d, axis=0)  # (N, 17, 3)
        self.poses_2d = np.concatenate(self.poses_2d, axis=0)  # (N, 17, 2)

        print(f"[{split.upper()}] Загружено: {len(self.poses_3d):,} кадров")
        print(f"  3D форма: {self.poses_3d.shape}")
        print(f"  2D форма: {self.poses_2d.shape}")

        if normalize:
            # Нормализуем 2D относительно таза (joint 0)
            self.poses_2d = self.poses_2d - self.poses_2d[:, :1, :]

            # Нормализуем 3D: вычитаем таз, переводим в метры
            self.poses_3d = self.poses_3d - self.poses_3d[:, :1, :]

        # Строим матрицу смежности один раз
        A = build_adjacency_matrix()
        self.A = torch.FloatTensor(normalize_adjacency(A))

    def __len__(self):
        return len(self.poses_3d)

    def __getitem__(self, idx):
        pose_2d = torch.FloatTensor(self.poses_2d[idx])  # (17, 2)
        pose_3d = torch.FloatTensor(self.poses_3d[idx])  # (17, 3)
        return pose_2d, pose_3d, self.A


def get_dataloaders(batch_size=64, num_workers=4):
    """Создаёт train и test DataLoader для Human3.6M."""
    from torch.utils.data import DataLoader

    train_ds = Human36MDataset(split='train')
    test_ds  = Human36MDataset(split='test')

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=True
    )
    return train_loader, test_loader


if __name__ == '__main__':
    # Быстрый тест загрузчика
    print("Тестируем Human36MDataset...")
    ds = Human36MDataset(split='train')
    p2d, p3d, A = ds[0]
    print(f"2D поза: {p2d.shape}  — (17 суставов × 2 координаты)")
    print(f"3D поза: {p3d.shape}  — (17 суставов × 3 координаты)")
    print(f"Матрица смежности: {A.shape}  — (17×17)")
    print(f"Рёбер в скелете: {len(H36M_EDGES)}")
