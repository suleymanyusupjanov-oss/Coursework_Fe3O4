"""
========================================================================
AUTO DIGITIZE XRD — авто-извлечение 2θ vs intensity из PNG XRD-графика.

Использует только PIL+numpy (без cv2). Алгоритм:
  1. Загружаем PNG в greyscale
  2. Находим bounding box оси (по чёрной рамке)
  3. Для каждого x-пикселя ищем САМЫЙ ВЕРХНИЙ чёрный пиксель кривой
  4. Конвертируем пиксельные координаты в (2θ, intensity) по известным axis-limits
  5. Нормируем intensity в [0,1], сохраняем как .xy

ИСПОЛЬЗОВАНИЕ:
    py -3 CODE/auto_digitize_xrd.py <png_path> <out_xy_path> \\
        --x-min 10 --x-max 90 --y-max 100 \\
        --left-px 60 --right-px 580 --top-px 30 --bottom-px 350

Если параметры пикселей не заданы — auto-detect по чёрной рамке.

ВАЖНО: качество зависит от чистоты PNG (надписи поверх кривой мешают).
       Для XRD figure с подписями (220), (311) и т.д. — алгоритм извлечёт
       пики правильно (они выше подписей).
========================================================================
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def find_axis_box(img_gray: np.ndarray, dark_threshold: int = 80
                  ) -> tuple[int, int, int, int]:
    """Простая эвристика: ищем самые длинные горизонтальную и вертикальную
    линии чёрных пикселей — это оси.

    Возвращает (left, right, top, bottom) в пикселях."""
    h, w = img_gray.shape
    mask = img_gray < dark_threshold

    # Длины строк (для x-оси внизу) и колонок (для y-оси слева)
    row_blacks = mask.sum(axis=1)
    col_blacks = mask.sum(axis=0)

    # Bottom = строка с максимальным числом чёрных в нижней половине
    bottom = h // 2 + int(np.argmax(row_blacks[h // 2:]))
    # Top = строка с максимальным числом чёрных в верхней половине
    top = int(np.argmax(row_blacks[:h // 2]))

    # Left = колонка с max чёрных в левой половине
    left = int(np.argmax(col_blacks[:w // 2]))
    # Right = колонка с max чёрных в правой половине
    right = w // 2 + int(np.argmax(col_blacks[w // 2:]))

    return left, right, top, bottom


def extract_curve(img_gray: np.ndarray,
                  left: int, right: int, top: int, bottom: int,
                  dark_threshold: int = 100) -> np.ndarray:
    """Для каждого x в [left+1, right-1] ищет самый ВЕРХНИЙ чёрный пиксель
    в столбце (это вершина кривой). Возвращает массив y-пикселей.
    Отсутствие данных = NaN."""
    h, w = img_gray.shape
    xs = np.arange(left + 2, right - 1)
    ys = np.full_like(xs, np.nan, dtype=float)
    for i, x in enumerate(xs):
        col = img_gray[top + 2:bottom - 1, x]
        dark_mask = col < dark_threshold
        if dark_mask.any():
            # Берём первый чёрный сверху = верх кривой
            ys[i] = top + 2 + int(np.argmax(dark_mask))
    return xs, ys


def pixels_to_coords(xs_px: np.ndarray, ys_px: np.ndarray,
                     left: int, right: int, top: int, bottom: int,
                     x_min: float, x_max: float,
                     y_min: float, y_max: float
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Преобразование пиксельных координат в реальные."""
    # X: linear interp (left → x_min, right → x_max)
    xs = x_min + (xs_px - left) * (x_max - x_min) / (right - left)
    # Y: ОБРАТНОЕ (top → y_max, bottom → y_min, т.к. в PNG y растёт вниз)
    ys = y_max - (ys_px - top) * (y_max - y_min) / (bottom - top)
    return xs, ys


def fill_nans(ys: np.ndarray) -> np.ndarray:
    """Линейная интерполяция NaN-значений."""
    valid = ~np.isnan(ys)
    if valid.sum() < 2:
        return ys
    return np.interp(
        np.arange(len(ys)),
        np.where(valid)[0],
        ys[valid],
    )


def normalize_intensity(ys: np.ndarray) -> np.ndarray:
    """Нормировка в [0,1]: baseline → 0, максимум → 1."""
    baseline = np.percentile(ys, 5)  # baseline ≈ 5-й процентиль
    ys_b = ys - baseline
    if ys_b.max() > 0:
        ys_b = ys_b / ys_b.max()
    return np.clip(ys_b, 0.0, 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("png", help="Путь к PNG с XRD-графиком")
    p.add_argument("out", help="Путь для выхода (.xy формат, 2 колонки)")
    p.add_argument("--x-min", type=float, default=10.0)
    p.add_argument("--x-max", type=float, default=90.0)
    p.add_argument("--y-min", type=float, default=0.0)
    p.add_argument("--y-max", type=float, default=100.0)
    p.add_argument("--left-px", type=int, default=None)
    p.add_argument("--right-px", type=int, default=None)
    p.add_argument("--top-px", type=int, default=None)
    p.add_argument("--bottom-px", type=int, default=None)
    p.add_argument("--n-out", type=int, default=1400,
                   help="Кол-во точек ресэмплинга для совместимости с M1")
    p.add_argument("--out-x-min", type=float, default=10.0,
                   help="Куда ресэмплить: x-min итоговой сетки")
    p.add_argument("--out-x-max", type=float, default=80.0,
                   help="x-max итоговой сетки (M1 ждёт 10-80°)")
    args = p.parse_args()

    # Загружаем RGB, потом маскируем только чисто чёрные пиксели (без красных надписей)
    img_rgb = np.asarray(Image.open(args.png).convert("RGB"))
    R, G, B = img_rgb[..., 0], img_rgb[..., 1], img_rgb[..., 2]
    # Чёрные = все 3 канала тёмные И близки друг к другу (не цветные)
    # Красные надписи: R > 100, G < 80, B < 80 — отсекаем
    black_mask = (R < 80) & (G < 80) & (B < 80)
    # Greyscale для axis detection
    img_arr_for_axes = np.asarray(Image.open(args.png).convert("L"))
    # Для extract_curve используем NEGATIVE маски: 255 где чёрно, 0 иначе
    img_arr = np.where(black_mask, 0, 255).astype(np.uint8)
    print(f"[png] shape: {img_arr.shape}, black px: {black_mask.sum()}")

    # Auto-detect axis box если не задан
    if any(v is None for v in (args.left_px, args.right_px,
                               args.top_px, args.bottom_px)):
        L, R, T, B = find_axis_box(img_arr_for_axes)
        print(f"[axes auto] left={L} right={R} top={T} bottom={B}")
    else:
        L, R, T, B = args.left_px, args.right_px, args.top_px, args.bottom_px

    xs_px, ys_px = extract_curve(img_arr, L, R, T, B)
    ys_px = fill_nans(ys_px)

    xs_real, ys_real = pixels_to_coords(
        xs_px, ys_px, L, R, T, B,
        args.x_min, args.x_max, args.y_min, args.y_max,
    )
    ys_real = normalize_intensity(ys_real)

    # Ресэмплинг на M1-совместимую сетку (10-80°, 1400 точек)
    grid = np.linspace(args.out_x_min, args.out_x_max, args.n_out)
    ys_grid = np.interp(grid, xs_real, ys_real, left=0.0, right=0.0)
    ys_grid = np.clip(ys_grid, 0.0, 1.0)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.column_stack([grid, ys_grid])
    np.savetxt(out_path, arr, fmt="%.4f", delimiter=" ")
    print(f"[save] {out_path} ({len(grid)} точек, диапазон "
          f"{grid.min():.1f}-{grid.max():.1f}°)")

    # Sanity: 3 топ-пика
    peaks_idx = []
    for i in range(2, len(ys_grid) - 2):
        if ys_grid[i] > 0.3 and ys_grid[i] > ys_grid[i-1] and ys_grid[i] > ys_grid[i+1]:
            peaks_idx.append(i)
    peaks_idx.sort(key=lambda i: -ys_grid[i])
    print(f"[peaks top-5] {[f'{grid[i]:.1f}° (I={ys_grid[i]:.2f})' for i in peaks_idx[:5]]}")


if __name__ == "__main__":
    main()
