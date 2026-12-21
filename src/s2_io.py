from pathlib import Path
import av
import numpy as np
import torch

def inspect_video(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        pts = np.array([float(f.pts * f.time_base) for f in container.decode(stream)], dtype=np.float64)
        if stream.duration is None:
            raise ValueError("У этого файла не указана длительность потока")
        end_s = float(((stream.start_time or 0) + stream.duration) * stream.time_base)
    if len(pts) < 2 or np.any(np.diff(pts) <= 0) or end_s <= pts[-1]:
        raise ValueError("Проверьте временную шкалу файла")
    return pts, end_s

def decode_indices(path, indices):
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0 or np.any(indices < 0):
        raise ValueError("Нужен непустой одномерный массив индексов")
    wanted = set(indices.tolist())
    images, times = {}, {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for index, frame in enumerate(container.decode(stream)):
            if index in wanted:
                images[index] = frame.to_ndarray(format="rgb24")
                times[index] = float(frame.pts * frame.time_base)
            if index >= int(indices.max()):
                break
    if wanted != set(images):
        raise ValueError("Некоторые индексы выходят за границу записи")
    array = np.stack([images[int(i)] for i in indices])
    return torch.from_numpy(array).permute(0, 3, 1, 2), np.array([times[int(i)] for i in indices])
