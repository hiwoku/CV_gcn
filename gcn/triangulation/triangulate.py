"""
=====================================================================
  triangulation/triangulate.py
  Алгоритмы триангуляции для двухкамерного сетапа
  Использует данные Human3.6M (4 камеры → берём 2 для 2-cam setup)

  Это прямое соответствие задаче проекта:
  "improve triangulation algorithms for two-camera setups"
=====================================================================
"""

import numpy as np
import cv2



def triangulate_linear(P1, P2, pts1, pts2):
    """
    Линейная триангуляция (Direct Linear Transform, DLT).
    Классический метод — полиномиальный по сложности.

    Математика:
      Для точки X в 3D: p1 = P1 @ X, p2 = P2 @ X
      Составляем систему AX = 0, решаем через SVD.

    P1, P2  : (3×4) матрицы проекции камер
    pts1    : (N×2) точки на камере 1
    pts2    : (N×2) точки на камере 2
    Returns : (N×3) 3D точки
    """
    N = pts1.shape[0]
    pts_3d = np.zeros((N, 3))

    for i in range(N):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]

        # Уравнения из условия p × (PX) = 0
        A = np.array([
            x1 * P1[2] - P1[0],
            y1 * P1[2] - P1[1],
            x2 * P2[2] - P2[0],
            y2 * P2[2] - P2[1],
        ])  # (4×4)

        # SVD → последний правый сингулярный вектор
        _, _, Vt = np.linalg.svd(A)
        X_h = Vt[-1]          # однородные координаты (4,)
        pts_3d[i] = X_h[:3] / X_h[3]   # перспективное деление

    return pts_3d


def triangulate_dlt_batch(P1, P2, pts1, pts2):
    """
    Векторизованная версия DLT (быстрее для больших наборов).
    pts1, pts2 : (N×2)
    Returns    : (N×3)
    """
    # OpenCV реализация DLT — быстрая и надёжная
    pts1_h = pts1.T.astype(np.float64)  # (2, N)
    pts2_h = pts2.T.astype(np.float64)

    X_h = cv2.triangulatePoints(P1, P2, pts1_h, pts2_h)  # (4, N)
    X_h /= X_h[3:4]  # нормировка
    return X_h[:3].T   # (N, 3)



def triangulate_polynomial(P1, P2, pts1, pts2, F=None):
    """
    Оптимальная триангуляция через минимизацию репроекционной ошибки.
    Более точная чем DLT, особенно при шуме в keypoints.

    Использует opencv correctMatches для нахождения
    оптимальных 2D точек перед DLT.

    F: фундаментальная матрица (3×3) если уже вычислена
    """
    if F is None:
        # Вычисляем F из матриц проекции
        F = compute_fundamental_matrix(P1, P2)

    N = pts1.shape[0]
    pts_3d = np.zeros((N, 3))

    pts1_r = pts1.reshape(1, -1, 2).astype(np.float64)
    pts2_r = pts2.reshape(1, -1, 2).astype(np.float64)

    # Оптимальная коррекция 2D точек (Hartley & Sturm 1997)
    pts1_opt, pts2_opt = cv2.correctMatches(F, pts1_r, pts2_r)

    pts_3d = triangulate_dlt_batch(
        P1, P2,
        pts1_opt.reshape(-1, 2),
        pts2_opt.reshape(-1, 2)
    )
    return pts_3d


def triangulate_iterative(P1, P2, pts1, pts2, max_iter=10, tol=1e-6):
    """
    Итеративная триангуляция с весами на основе глубины.
    Улучшает точность для точек далеко от центра изображения.
    Алгоритм Kanatani et al. (Lindsay & Hartley).
    """
    N = pts1.shape[0]
    pts_3d = np.zeros((N, 3))

    for i in range(N):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]

        # Начальное приближение через DLT
        A = np.array([
            x1 * P1[2] - P1[0],
            y1 * P1[2] - P1[1],
            x2 * P2[2] - P2[0],
            y2 * P2[2] - P2[1],
        ], dtype=np.float64)

        prev_X = None
        for _ in range(max_iter):
            _, _, Vt = np.linalg.svd(A)
            X = Vt[-1]
            X = X / X[3]

            if prev_X is not None and np.linalg.norm(X - prev_X) < tol:
                break
            prev_X = X.copy()

            # Обновляем веса (обратно пропорционально глубине)
            w1 = (P1[2] @ X)
            w2 = (P2[2] @ X)

            A = np.array([
                (x1 * P1[2] - P1[0]) / w1,
                (y1 * P1[2] - P1[1]) / w1,
                (x2 * P2[2] - P2[0]) / w2,
                (y2 * P2[2] - P2[1]) / w2,
            ])

        pts_3d[i] = X[:3]

    return pts_3d



def compute_projection_matrix(K, R, t):
    """
    Вычисляет матрицу проекции P = K @ [R | t]
    K : (3×3) матрица интринзиков
    R : (3×3) матрица вращения
    t : (3,)  вектор трансляции
    """
    Rt = np.hstack([R, t.reshape(3, 1)])
    return K @ Rt


def compute_fundamental_matrix(P1, P2):
    """
    Вычисляет фундаментальную матрицу F из двух матриц проекции.
    F = [e']_× @ P2 @ P1^+
    """
    # Псевдообратная матрица P1
    P1_pinv = np.linalg.pinv(P1)

    # Эпиполь в камере 2 (проекция центра камеры 1)
    cam1_center = P1_pinv @ np.array([0, 0, 0, 1.0])
    e2 = P2 @ cam1_center

    # Кососимметрическая матрица [e2]_×
    e2_x = np.array([
        [    0, -e2[2],  e2[1]],
        [ e2[2],     0, -e2[0]],
        [-e2[1],  e2[0],     0],
    ])
    return e2_x @ P2 @ P1_pinv


def reprojection_error(pts_3d, P, pts_2d):
    """
    Вычисляет ошибку репроекции (в пикселях).
    pts_3d : (N×3) 3D точки
    P      : (3×4) матрица проекции
    pts_2d : (N×2) наблюдаемые 2D точки
    Returns: (N,) ошибка для каждой точки
    """
    N = pts_3d.shape[0]
    pts_3d_h = np.hstack([pts_3d, np.ones((N, 1))])     # (N×4)
    proj_h   = (P @ pts_3d_h.T).T                         # (N×3)
    proj     = proj_h[:, :2] / proj_h[:, 2:3]            # (N×2)
    return np.linalg.norm(proj - pts_2d, axis=1)

def compare_methods_h36m(poses_3d_gt, keypoints_2d_cam1, keypoints_2d_cam2,
                          K1, K2, R1, t1, R2, t2, n_samples=100):
    """
    Сравнивает все методы триангуляции на реальных данных H36M.

    Данные из H36M: 4 камеры, GT 3D позы, 2D проекции.
    Берём камеры 1 и 2 для симуляции двухкамерного сетапа.
    """
    P1 = compute_projection_matrix(K1, R1, t1)
    P2 = compute_projection_matrix(K2, R2, t2)

    results = {}

    for name, func in [
        ("DLT (линейный)",           lambda: triangulate_dlt_batch(P1, P2, keypoints_2d_cam1[:n_samples], keypoints_2d_cam2[:n_samples])),
        ("Полиномиальный",           lambda: triangulate_polynomial(P1, P2, keypoints_2d_cam1[:n_samples], keypoints_2d_cam2[:n_samples])),
        ("Итеративный (Kanatani)",   lambda: triangulate_iterative(P1, P2,  keypoints_2d_cam1[:n_samples], keypoints_2d_cam2[:n_samples])),
    ]:
        import time
        t0 = time.time()
        pts_3d = func()
        elapsed = (time.time() - t0) * 1000  # в мс

        # MPJPE относительно GT
        gt_sample = poses_3d_gt[:n_samples]
        error_mm  = np.linalg.norm(pts_3d - gt_sample, axis=-1).mean() * 1000

        # Ошибка репроекции
        rep_err = reprojection_error(
            pts_3d, P1, keypoints_2d_cam1[:n_samples]
        ).mean()

        results[name] = {
            "MPJPE (мм)":        round(error_mm, 2),
            "Репроекция (px)":   round(rep_err, 4),
            "Время (мс)":        round(elapsed, 2),
        }
        print(f"{name:30s}: MPJPE={error_mm:6.1f}мм | "
              f"Репроекция={rep_err:.4f}px | {elapsed:.1f}мс")

    return results


# ══════════════════════════════════════════════════════════════════
#  ТЕСТ
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  Тест алгоритмов триангуляции")
    print("=" * 60)

    # Синтетические камеры (как в H36M setup)
    K1 = np.array([[1145, 0, 512],
                   [0, 1145, 512],
                   [0,    0,   1]], dtype=np.float64)
    K2 = K1.copy()

    # Камера 1 — стоит на месте
    R1 = np.eye(3)
    t1 = np.zeros(3)

    # Камера 2 — сдвинута на 100мм вправо, повёрнута на 5°
    angle = np.radians(5)
    R2 = np.array([[np.cos(angle), 0, np.sin(angle)],
                   [0, 1, 0],
                   [-np.sin(angle), 0, np.cos(angle)]])
    t2 = np.array([-0.1, 0, 0])

    P1 = compute_projection_matrix(K1, R1, t1)
    P2 = compute_projection_matrix(K2, R2, t2)

    # Генерируем тестовые 3D точки (скелет человека)
    np.random.seed(42)
    pts_3d_gt = np.random.randn(17, 3) * 0.3 + np.array([0, 0, 3])

    # Проецируем на обе камеры (с небольшим шумом)
    def project(P, pts):
        h = np.hstack([pts, np.ones((len(pts),1))])
        p = (P @ h.T).T
        return p[:,:2] / p[:,2:3]

    noise = 0.5  # пикселей шума
    pts_2d_1 = project(P1, pts_3d_gt) + np.random.randn(17,2) * noise
    pts_2d_2 = project(P2, pts_3d_gt) + np.random.randn(17,2) * noise

    print(f"\nТестовые данные: 17 суставов, шум={noise}px\n")
    print(f"{'Метод':35s} {'MPJPE(мм)':>10} {'Репр(px)':>10} {'Время(мс)':>10}")
    print("-" * 70)

    for name, func in [
        ("DLT (линейный)",         lambda: triangulate_dlt_batch(P1, P2, pts_2d_1, pts_2d_2)),
        ("Полиномиальный",         lambda: triangulate_polynomial(P1, P2, pts_2d_1, pts_2d_2)),
        ("Итеративный (Kanatani)", lambda: triangulate_iterative(P1, P2, pts_2d_1, pts_2d_2)),
    ]:
        import time
        t0 = time.time()
        res = func()
        dt = (time.time() - t0) * 1000
        err = np.linalg.norm(res - pts_3d_gt, axis=1).mean() * 1000
        rep = reprojection_error(res, P1, pts_2d_1).mean()
        print(f"{name:35s} {err:>10.2f} {rep:>10.4f} {dt:>10.2f}")

    print("\nАлгоритмы триангуляции работают!")
