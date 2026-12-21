import numpy as np

def time_grid(start_s, count, step_s):
    if not isinstance(count, (int, np.integer)) or count < 1 or step_s <= 0:
        raise ValueError("Нужны положительные count и step_s")
    # TODO 1a: вернуть одномерный np.ndarray, dtype=float64.
    return float(start_s) + np.arange(count, dtype=np.float64) * float(step_s)

def playing_indices(pts_s, end_s, requested_s):
    pts = np.asarray(pts_s, dtype=np.float64)
    requested = np.asarray(requested_s, dtype=np.float64)
    if pts.ndim != 1 or len(pts) == 0 or not np.all(np.isfinite(pts)):
        raise ValueError("Некорректные метки кадров")
    if np.any(np.diff(pts) <= 0) or not np.isfinite(end_s) or end_s <= pts[-1]:
        raise ValueError("Некорректные границы записи")
    if requested.ndim != 1 or not np.all(np.isfinite(requested)):
        raise ValueError("Некорректные запросы")
    # TODO 1b: проверить границы и выбрать индексы по PTS, не через среднюю частоту.
    if np.any(requested < pts[0]) or np.any(requested >= end_s):
        raise ValueError("Запрос за границами записи")
    return np.searchsorted(pts, requested, side="right") - 1
