"""
Single-beat raw-waveform dataset with RR-interval features.

Contrast with ecg_dataset.py (10 s spectrogram images): here each sample is a
tight window centered on one annotated R-peak, kept as the raw (z-scored)
waveform so QRS morphology is preserved, plus the previous/next RR intervals —
the rhythm context that separates ectopic from normal beats.

__getitem__ returns ((waveform[1, win], rr[2]), label).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import wfdb
from torch.utils.data import Dataset

from ecg_dataset import DEFAULT_CLASS_MAP


@dataclass
class BeatSample:
    record_path: str
    center_sample: int
    label: int
    prev_rr: float   # seconds
    next_rr: float   # seconds


# RR standardization constants (typical adult: ~0.8 s mean, ~0.2 s spread).
_RR_MEAN, _RR_STD = 0.8, 0.25


class BeatWaveformDataset(Dataset):
    def __init__(
        self,
        record_paths: Sequence[str],
        class_map: dict | None = None,
        fs: int = 360,
        window_seconds: float = 0.7,
        channels: Sequence[int] = (0,),
        annotation_ext: str = "atr",
        cache_signals: bool = True,
    ):
        self.class_map = dict(class_map or DEFAULT_CLASS_MAP)
        self.fs = fs
        self.win = int(round(window_seconds * fs))
        self.channels = list(channels)
        self.annotation_ext = annotation_ext
        self.cache_signals = cache_signals
        self._sig_cache: dict[str, np.ndarray] = {}
        self.samples: list[BeatSample] = self._index(record_paths)

    def _index(self, record_paths) -> list[BeatSample]:
        half = self.win // 2
        out: list[BeatSample] = []
        for path in record_paths:
            ann = wfdb.rdann(path, self.annotation_ext)
            siglen = wfdb.rdheader(path).sig_len
            samp = ann.sample
            syms = ann.symbol
            n = len(samp)
            for i in range(n):
                label = self.class_map.get(syms[i])
                if label is None:
                    continue
                c = int(samp[i])
                if c - half < 0 or c + half > siglen:
                    continue
                # RR intervals in seconds; fall back to the available neighbor.
                prev_rr = (samp[i] - samp[i - 1]) / self.fs if i > 0 else np.nan
                next_rr = (samp[i + 1] - samp[i]) / self.fs if i < n - 1 else np.nan
                if np.isnan(prev_rr):
                    prev_rr = next_rr
                if np.isnan(next_rr):
                    next_rr = prev_rr
                if np.isnan(prev_rr):
                    prev_rr = next_rr = _RR_MEAN
                out.append(BeatSample(path, c, label, float(prev_rr),
                                      float(next_rr)))
        return out

    def _signal(self, path: str) -> np.ndarray:
        if path in self._sig_cache:
            return self._sig_cache[path]
        sig = wfdb.rdrecord(path).p_signal
        if self.cache_signals:
            self._sig_cache[path] = sig
        return sig

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        sig = self._signal(s.record_path)
        half = self.win // 2
        start = s.center_sample - half
        seg = sig[start: start + self.win, self.channels]   # (win, C)
        seg = np.asarray(seg, dtype=np.float32).T            # (C, win)
        # per-channel z-score: removes baseline/amplitude differences across patients
        mu = seg.mean(axis=1, keepdims=True)
        sd = seg.std(axis=1, keepdims=True) + 1e-6
        seg = (seg - mu) / sd
        wave = torch.from_numpy(seg)                         # (C, win)
        rr = torch.tensor([(s.prev_rr - _RR_MEAN) / _RR_STD,
                           (s.next_rr - _RR_MEAN) / _RR_STD], dtype=torch.float32)
        return (wave, rr), s.label

    @property
    def labels(self) -> np.ndarray:
        return np.array([s.label for s in self.samples], dtype=np.int64)

    @property
    def num_classes(self) -> int:
        return len(set(self.class_map.values()))

    def class_names(self) -> list[str]:
        inv: dict[int, str] = {}
        for sym, cid in self.class_map.items():
            inv.setdefault(cid, sym)
        return [inv[i] for i in range(self.num_classes)]


if __name__ == "__main__":
    ds = BeatWaveformDataset(["mit-bih/100"])
    print(f"{len(ds)} beats, classes {ds.class_names()}")
    (w, rr), y = ds[0]
    print("wave", w.shape, "rr", rr.tolist(), "label", y)
