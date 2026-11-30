# -*- coding: utf-8 -*-
"""ДЗ: шаблон. Заполните TODO; команды и контракт — в README.md."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('Точки должны быть конечными и непустыми')
    centre = points.mean(axis=0)
    mean_distance = np.linalg.norm(points - centre, axis=1).mean()
    if mean_distance <= np.finfo(np.float64).eps:
        raise ValueError('Совпавшие точки нельзя нормализовать')
    scale = np.sqrt(2.0) / mean_distance
    T = np.array([[scale, 0.0, -scale * centre[0]],
                  [0.0, scale, -scale * centre[1]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    normalized = project(points, T)
    return normalized, T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError('Для гомографии нужны как минимум четыре пары точек')
    src_n, T_src = normalize_points(src)
    dst_n, T_dst = normalize_points(dst)
    x, y = src_n.T
    u, v = dst_n.T
    zeros = np.zeros(len(src))
    ones = np.ones(len(src))
    A = np.empty((2 * len(src), 9), dtype=np.float64)
    A[0::2] = np.column_stack((-x, -y, -ones, zeros, zeros, zeros,
                               u * x, u * y, u))
    A[1::2] = np.column_stack((zeros, zeros, zeros, -x, -y, -ones,
                               v * x, v * y, v))
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError('Вырожденная конфигурация точек')
    _, _, vt = np.linalg.svd(A, full_matrices=True)
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ Hn @ T_src
    if not np.isfinite(H).all() or abs(H[2, 2]) <= 1e-12:
        raise ValueError('Не удалось устойчиво оценить гомографию')
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError('Для RANSAC нужны как минимум четыре пары')
    if threshold <= 0 or iterations <= 0:
        raise ValueError('Порог и число итераций должны быть положительными')
    rng = np.random.default_rng(seed)
    best_mask, best_count, best_error = None, 0, np.inf
    for _ in range(iterations):
        sample = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt(src[sample], dst[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = np.linalg.norm(project(src, H) - dst, axis=1)
        mask = np.isfinite(errors) & (errors <= threshold)
        count = int(mask.sum())
        mean_error = float(errors[mask].mean()) if count else np.inf
        if count > best_count or (count == best_count and mean_error < best_error):
            best_mask, best_count, best_error = mask, count, mean_error
    if best_mask is None or best_count < 4:
        raise ValueError('RANSAC не нашёл гомографию')
    H = dlt(src[best_mask], dst[best_mask])
    errors = np.linalg.norm(project(src, H) - dst, axis=1)
    mask = np.isfinite(errors) & (errors <= threshold)
    if mask.sum() >= 4 and not np.array_equal(mask, best_mask):
        H = dlt(src[mask], dst[mask])
        errors = np.linalg.norm(project(src, H) - dst, axis=1)
        mask = np.isfinite(errors) & (errors <= threshold)
    return H, mask


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    if detector == 'sift':
        feature = cv2.SIFT_create()
        norm = cv2.NORM_L2
    elif detector == 'orb':
        feature = cv2.ORB_create(nfeatures=3000)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError('Детектор должен быть sift или orb')
    key1, desc1 = feature.detectAndCompute(image1, None)
    key2, desc2 = feature.detectAndCompute(image2, None)
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        raise ValueError('Недостаточно признаков')
    pairs = cv2.BFMatcher(norm).knnMatch(desc1, desc2, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < ratio * n.distance]
    if len(good) < 4:
        raise ValueError('Недостаточно согласованных соответствий')
    src = np.float64([key1[m.queryIdx].pt for m in good])
    dst = np.float64([key2[m.trainIdx].pt for m in good])
    return src, dst


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    if not images or len(images) != len(transforms):
        raise ValueError('Число изображений и преобразований должно совпадать')
    warped_corners = [project(image_corners(image), H)
                      for image, H in zip(images, transforms)]
    all_corners = np.concatenate(warped_corners)
    if not np.isfinite(all_corners).all():
        raise ValueError('Холст панорамы неограничен')
    minimum = np.floor(all_corners.min(axis=0))
    maximum = np.ceil(all_corners.max(axis=0))
    width, height = (maximum - minimum + 1).astype(int)
    shift = np.array([[1.0, 0.0, -minimum[0]],
                      [0.0, 1.0, -minimum[1]],
                      [0.0, 0.0, 1.0]])
    total = np.zeros((height, width, 3), np.float64)
    weights = np.zeros((height, width), np.float64)
    for image, H in zip(images, transforms):
        mapping = shift @ np.asarray(H, np.float64)
        warped = cv2.warpPerspective(image, mapping, (width, height)).astype(np.float64)
        source_mask = np.full(image.shape[:2], 255, np.uint8)
        coverage = cv2.warpPerspective(source_mask, mapping, (width, height),
                                       flags=cv2.INTER_NEAREST) > 0
        # Расстояние до края даёт мягкий шов; +1 сохраняет ненулевой вес на границе.
        distance = cv2.distanceTransform(coverage.astype(np.uint8), cv2.DIST_L2, 3)
        weight = np.where(coverage, distance + 1.0, 0.0)
        total += warped * weight[..., None]
        weights += weight
    result = np.zeros_like(total, dtype=np.uint8)
    covered = weights > 0
    result[covered] = np.clip(np.rint(total[covered] / weights[covered, None]),
                              0, 255).astype(np.uint8)
    return result, shift


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    if not 0 <= alpha <= 1:
        raise ValueError('alpha должен лежать в [0, 1]')
    current = np.asarray(current, np.float64)
    if previous is None or alpha == 1:
        return current / current[2, 2]
    old_points = project(corners, previous)
    new_points = project(corners, current)
    return dlt(corners, (1.0 - alpha) * old_points + alpha * new_points)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    if not 0 <= opacity <= 1:
        raise ValueError('opacity должен лежать в [0, 1]')
    h, w = frame.shape[:2]
    warped = cv2.warpPerspective(texture, np.asarray(H, np.float64), (w, h))
    mask = cv2.warpPerspective(np.full(texture.shape[:2], 255, np.uint8),
                               np.asarray(H, np.float64), (w, h),
                               flags=cv2.INTER_NEAREST) > 0
    result = frame.copy()
    result[mask] = np.clip(np.rint((1.0 - opacity) * frame[mask].astype(np.float64)
                                   + opacity * warped[mask].astype(np.float64)),
                           0, 255).astype(np.uint8)
    return result


def stitch(images, detector='sift', ratio=0.75, seed=0):
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    panorama, _ = feather_blend(images, transforms)
    return panorama, reports


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4, display=False):
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                a, b = match_points(reference, frame, detector)
                H, _ = ransac_homography(a, b, iterations=150)
                previous = smooth_homography(previous, H, image_corners(reference), alpha)
                # Текстура масштабируется в размер опорного изображения.
                tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
                frame = overlay(frame, tex, previous)
                tracked += 1
            except ValueError:
                previous = None  # При потере цели старую H не рисуем.
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    return dict(frames=count, tracked=tracked, fps=count / elapsed)


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, alpha=args.alpha, display=args.display)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
