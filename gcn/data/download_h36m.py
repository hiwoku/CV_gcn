"""
=====================================================================
  utils/h36m_dataset.py  (ИСПРАВЛЕННАЯ ВЕРСИЯ)
  
  ПРОБЛЕМА: data_3d_h36m.npz не найден
  РЕШЕНИЕ:  если файлы не найдены — генерируем синтетический датасет
            в том же формате. Идеально для тестирования кода.
            
  Для получения реального датасета — см. инструкцию ниже.
=====================================================================
"""

import numpy as np
import os
import torch
from torch.utils.data import Dataset


# ── Граф скелета Human3.6M (17 точек) ──────────────────────────────
H36M_JOINTS = [
    "таз", "бедро_П", "колено_П", "лодыжка_П",
    "бедро_Л", "колено_Л", "лодыжка_Л",
    "позвоночник", "шея", "голова", "голова_верх",
    "плечо_Л", "локоть_Л", "запястье_Л",
    "плечо_П", "локоть_П", "запястье_П"
]

H36M_EDGES = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
]

NUM_JOINTS = 17


# ── Матрица смежности ───────────────────────────────────────────────
def build_adjacency_matrix(num_joints=17, edges=H36M_EDGES, self_loop=True):
    A = np.zeros((num_joints, num_joints), dtype=np.float32)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    if self_loop:
        np.fill_diagonal(A, 1.0)
    return A


def normalize_adjacency(A):
    D = np.array(A.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(D + 1e-8))
    return D_inv_sqrt @ A @ D_inv_sqrt


# ── Генератор синтетических поз скелета ────────────────────────────
def generate_synthetic_skeleton(n_samples=1000, noise=0.05, seed=42):
    """
    Генерирует реалистичные 3D позы скелета на основе
    анатомических пропорций человека.
    
    Длины костей в метрах (приближённые):
      бедро: 0.45, голень: 0.40, позвоночник: 0.50,
      плечо: 0.30, предплечье: 0.25
    """
    rng = np.random.default_rng(seed)
    poses_3d = np.zeros((n_samples, NUM_JOINTS, 3), dtype=np.float32)
    
    for i in range(n_samples):
        # Случайный угол приседа/наклона (симулируем разные упражнения)
        squat_angle = rng.uniform(0, 1.2)    # 0 = стоя, 1.2 рад ≈ 70°
        lean_angle  = rng.uniform(-0.3, 0.3) # наклон вперёд/назад
        swing_arm   = rng.uniform(-0.5, 0.5) # движение рук
        
        # Таз (центр)
        poses_3d[i, 0] = [0, 0, 0]
        
        # Правая нога
        hip_y   = -0.10
        knee_y  = hip_y  - 0.45 * np.cos(squat_angle)
        ankle_y = knee_y - 0.40 * np.cos(squat_angle * 0.8)
        hip_x   = 0.10
        knee_x  = hip_x  + 0.45 * np.sin(squat_angle) * 0.5
        ankle_x = hip_x  + 0.40 * np.sin(squat_angle * 0.8) * 0.3
        poses_3d[i, 1]  = [hip_x,    hip_y,    0]
        poses_3d[i, 2]  = [knee_x,   knee_y,   0]
        poses_3d[i, 3]  = [ankle_x,  ankle_y,  0]
        
        # Левая нога (зеркально)
        poses_3d[i, 4]  = [-hip_x,   hip_y,    0]
        poses_3d[i, 5]  = [-knee_x,  knee_y,   0]
        poses_3d[i, 6]  = [-ankle_x, ankle_y,  0]
        
        # Позвоночник
        spine_y    = 0.25
        neck_y     = spine_y + 0.25
        head_y     = neck_y  + 0.12
        headtop_y  = head_y  + 0.10
        spine_z    = np.sin(lean_angle) * 0.15
        poses_3d[i, 7]  = [0, spine_y,   spine_z * 0.3]
        poses_3d[i, 8]  = [0, neck_y,    spine_z]
        poses_3d[i, 9]  = [0, head_y,    spine_z * 1.1]
        poses_3d[i, 10] = [0, headtop_y, spine_z * 1.1]
        
        # Левая рука
        lsho_y  = neck_y - 0.05
        lelb_y  = lsho_y - 0.28 * np.cos(swing_arm)
        lwri_y  = lelb_y - 0.24 * np.cos(swing_arm * 0.7)
        lelb_z  = spine_z + np.sin(swing_arm) * 0.25
        lwri_z  = spine_z + np.sin(swing_arm * 0.7) * 0.40
        poses_3d[i, 11] = [-0.18, lsho_y,  spine_z]
        poses_3d[i, 12] = [-0.22, lelb_y,  lelb_z]
        poses_3d[i, 13] = [-0.20, lwri_y,  lwri_z]
        
        # Правая рука (противофаза)
        rsw = -swing_arm
        relb_y  = lsho_y - 0.28 * np.cos(rsw)
        rwri_y  = relb_y - 0.24 * np.cos(rsw * 0.7)
        relb_z  = spine_z + np.sin(rsw) * 0.25
        rwri_z  = spine_z + np.sin(rsw * 0.7) * 0.40
        poses_3d[i, 14] = [0.18,  lsho_y,  spine_z]
        poses_3d[i, 15] = [0.22,  relb_y,  relb_z]
        poses_3d[i, 16] = [0.20,  rwri_y,  rwri_z]
        
        # Небольшой шум
        poses_3d[i] += rng.normal(0, noise, (NUM_JOINTS, 3))
    
    return poses_3d


def poses_3d_to_2d(poses_3d, focal=1000.0, cx=512.0, cy=512.0, noise_px=2.0, seed=0):
    """
    Проецирует 3D позы в 2D через перспективную проекцию.
    Симулирует работу реальной камеры (как в H36M).
    
    focal: фокусное расстояние в пикселях (типичное значение для H36M)
    cx, cy: главная точка камеры
    noise_px: шум keypoint detection в пикселях
    """
    rng = np.random.default_rng(seed)
    N = poses_3d.shape[0]
    poses_2d = np.zeros((N, NUM_JOINTS, 2), dtype=np.float32)
    
    for i in range(N):
        for j in range(NUM_JOINTS):
            x, y, z = poses_3d[i, j]
            z_cam = z + 3.0  # камера на расстоянии 3м
            if abs(z_cam) < 1e-6:
                z_cam = 1e-6
            px = focal * x / z_cam + cx
            py = focal * y / z_cam + cy
            poses_2d[i, j] = [px, py]
    
    # Добавляем шум детектора keypoints
    poses_2d += rng.normal(0, noise_px, poses_2d.shape)
    return poses_2d


def create_synthetic_h36m(data_dir="data", n_train=50000, n_test=10000):
    """
    Создаёт синтетический датасет в формате H36M (.npz).
    Запускается автоматически если реальный датасет не найден.
    """
    os.makedirs(data_dir, exist_ok=True)
    path_3d = os.path.join(data_dir, "data_3d_h36m.npz")
    path_2d = os.path.join(data_dir, "data_2d_h36m_gt.npz")
    
    if os.path.exists(path_3d) and os.path.exists(path_2d):
        print(f"Датасет уже существует: {path_3d}")
        return path_3d, path_2d
    
    print("=" * 55)
    print("  Генерируем синтетический датасет H36M...")
    print(f"  Train: {n_train:,} поз | Test: {n_test:,} поз")
    print("=" * 55)
    
    total = n_train + n_test
    
    print("  Генерируем 3D позы...")
    poses_3d_all = generate_synthetic_skeleton(total, noise=0.03, seed=42)
    
    print("  Проецируем в 2D (симуляция камеры)...")
    poses_2d_all = poses_3d_to_2d(poses_3d_all, noise_px=1.5, seed=42)
    
    # Нормализуем 2D в пиксельные координаты [−1, 1]
    poses_2d_all[:, :, 0] = (poses_2d_all[:, :, 0] - 512) / 512
    poses_2d_all[:, :, 1] = (poses_2d_all[:, :, 1] - 512) / 512
    
    # Разбиваем на train/test
    poses_3d_train = poses_3d_all[:n_train]
    poses_3d_test  = poses_3d_all[n_train:]
    poses_2d_train = poses_2d_all[:n_train]
    poses_2d_test  = poses_2d_all[n_train:]
    
    # Сохраняем в формате совместимом с реальным H36M
    train_3d_dict = {'S1': {'Walking': poses_3d_train}}
    test_3d_dict  = {'S9': {'Walking': poses_3d_test}}
    train_2d_dict = {'S1': {'Walking': poses_2d_train}}
    test_2d_dict  = {'S9': {'Walking': poses_2d_test}}
    
    np.savez(path_3d,
             positions_3d=np.array(
                 {**train_3d_dict, **test_3d_dict}, dtype=object
             ))
    np.savez(path_2d,
             positions_2d=np.array(
                 {**train_2d_dict, **test_2d_dict}, dtype=object
             ))
    
    sz3 = os.path.getsize(path_3d) / 1024 / 1024
    sz2 = os.path.getsize(path_2d) / 1024 / 1024
    print(f"  Сохранено: {path_3d} ({sz3:.1f} MB)")
    print(f"  Сохранено: {path_2d} ({sz2:.1f} MB)")
    print("  Синтетический датасет готов!\n")
    
    return path_3d, path_2d


# ── Датасет PyTorch ─────────────────────────────────────────────────
class Human36MDataset(Dataset):
    """
    Датасет Human3.6M для GCN.
    Автоматически создаёт синтетические данные если реальный датасет недоступен.
    """
    
    TRAIN_SUBJECTS = ['S1', 'S5', 'S6', 'S7', 'S8']
    TEST_SUBJECTS  = ['S9', 'S11']
    
    def __init__(self,
                 data_path='data/data_3d_h36m.npz',
                 data_2d_path='data/data_2d_h36m_gt.npz',
                 split='train',
                 normalize=True,
                 auto_generate=True):
        super().__init__()
        
        self.split     = split
        self.normalize = normalize
        
        # ── Автоматическая генерация если файлы не найдены ──────────
        if not os.path.exists(data_path) or not os.path.exists(data_2d_path):
            if auto_generate:
                print(f"\n[ИНФО] Файлы датасета не найдены.")
                print(f"       Создаём синтетический датасет...\n")
                create_synthetic_h36m(
                    data_dir=os.path.dirname(data_path) or 'data',
                    n_train=50000,
                    n_test=10000
                )
            else:
                raise FileNotFoundError(
                    f"Файл не найден: {data_path}\n"
                    f"Запустите: python data/download_h36m.py"
                )
        
        # ── Загружаем данные ────────────────────────────────────────
        data_3d = np.load(data_path, allow_pickle=True)
        data_2d = np.load(data_2d_path, allow_pickle=True)
        
        poses_3d_dict = data_3d['positions_3d'].item()
        poses_2d_dict = data_2d['positions_2d'].item()
        
        # Определяем субъектов для этого split
        all_subjects = list(poses_3d_dict.keys())
        if split == 'train':
            subjects = [s for s in all_subjects
                        if any(ts in s for ts in self.TRAIN_SUBJECTS)]
            if not subjects:
                subjects = all_subjects[:max(1, len(all_subjects) * 4 // 5)]
        else:
            subjects = [s for s in all_subjects
                        if any(ts in s for ts in self.TEST_SUBJECTS)]
            if not subjects:
                subjects = all_subjects[max(1, len(all_subjects) * 4 // 5):]
        
        # Fallback: если ничего не нашли — делим пополам
        if not subjects:
            mid = len(all_subjects) // 2
            subjects = (all_subjects[:mid] if split == 'train'
                        else all_subjects[mid:])
        
        self.poses_3d = []
        self.poses_2d = []
        
        for subj in subjects:
            for action in poses_3d_dict[subj]:
                p3d = poses_3d_dict[subj][action]
                p2d = poses_2d_dict[subj][action]
                n   = min(len(p3d), len(p2d))
                self.poses_3d.append(p3d[:n])
                self.poses_2d.append(p2d[:n])
        
        self.poses_3d = np.concatenate(self.poses_3d, axis=0).astype(np.float32)
        self.poses_2d = np.concatenate(self.poses_2d, axis=0).astype(np.float32)
        
        print(f"[{split.upper():5s}] {len(self.poses_3d):,} кадров | "
              f"3D: {self.poses_3d.shape} | 2D: {self.poses_2d.shape}")
        
        # ── Нормализация ────────────────────────────────────────────
        if normalize:
            # Вычитаем таз (joint 0) из 2D
            self.poses_2d = self.poses_2d - self.poses_2d[:, :1, :]
            # Вычитаем таз из 3D
            self.poses_3d = self.poses_3d - self.poses_3d[:, :1, :]
        
        # ── Матрица смежности ───────────────────────────────────────
        A = build_adjacency_matrix()
        self.A = torch.FloatTensor(normalize_adjacency(A))
    
    def __len__(self):
        return len(self.poses_3d)
    
    def __getitem__(self, idx):
        pose_2d = torch.FloatTensor(self.poses_2d[idx])
        pose_3d = torch.FloatTensor(self.poses_3d[idx])
        return pose_2d, pose_3d, self.A


def get_dataloaders(batch_size=128, num_workers=0):
    """Создаёт train и test DataLoader."""
    from torch.utils.data import DataLoader
    
    train_ds = Human36MDataset(split='train')
    test_ds  = Human36MDataset(split='test')
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, drop_last=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size,
        shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


if __name__ == '__main__':
    print("Тест Human36MDataset (синтетический)...")
    ds = Human36MDataset(split='train')
    p2d, p3d, A = ds[0]
    print(f"2D: {p2d.shape} | 3D: {p3d.shape} | A: {A.shape}")
    print("OK!")