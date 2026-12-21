import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import s2_sampling
import s2_transforms
import s2_io

class BasketballClips(Dataset):
    def __init__(self, path, pts_s, end_s, records, training=False, base_seed=42, epoch=0, size=112):
        self.path = str(path)
        self.pts_s = np.asarray(pts_s, dtype=np.float64)
        self.end_s = float(end_s)
        self.records = list(records)
        self.training, self.base_seed, self.epoch = training, base_seed, epoch
        self.size = size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        # TODO 3a: собрать клип и вернуть словарь по контракту ниже.
        # clip: float32 [3, 16, size, size]
        # clip_id: int
        # requested_s: float64 ndarray [16]
        # actual_s: float64 ndarray [16]
        # job_start, decode_start, decode_end, transform_start, transform_end: float (секунды)
        job_start = time.perf_counter()
        record = self.records[index]
        start = record["start_s"]
        clip_id = int(record["clip_id"])
        if self.training:
            rng = np.random.default_rng(np.random.SeedSequence([self.base_seed, self.epoch, clip_id]))
            start += float(rng.uniform(-0.1, 0.1))
        requested = s2_sampling.time_grid(start, 16, 0.125)
        ids = s2_sampling.playing_indices(self.pts_s, self.end_s, requested)
        decode_start = time.perf_counter()
        frames, actual = s2_io.decode_indices(self.path, ids)
        decode_end = time.perf_counter()
        transform_start = time.perf_counter()
        clip = s2_transforms.prepare_clip(frames, size=self.size)
        transform_end = time.perf_counter()
        return dict(clip=clip, clip_id=clip_id, requested_s=requested, actual_s=actual,
                    job_start=job_start, decode_start=decode_start, decode_end=decode_end,
                    transform_start=transform_start, transform_end=transform_end)

def worker_init(worker_id):
    torch.set_num_threads(1)

def make_loader(dataset, workers=0, batch_size=2, pin_memory=False):
    # TODO 3b: вернуть DataLoader. shuffle=False, drop_last=False.
    # При workers > 0: prefetch_factor=1, persistent_workers=True,
    # multiprocessing_context="spawn", worker_init_fn=worker_init, timeout=120.
    # При workers == 0: не передавать эти параметры.
    # pin_memory и batch_size передать из аргументов.
    kwargs = dict(batch_size=batch_size, num_workers=workers, shuffle=False,
                  drop_last=False, pin_memory=pin_memory)
    if workers > 0:
        kwargs.update(prefetch_factor=1, persistent_workers=True, multiprocessing_context="spawn",
                      worker_init_fn=worker_init, timeout=120)
    return DataLoader(dataset, **kwargs)
