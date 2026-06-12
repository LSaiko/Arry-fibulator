"""
ECG -> spectrogram dataset for arrhythmia classification.

Reads WFDB records (e.g. MIT-BIH Arrhythmia DB), extracts 10-second windows
centered on annotated beats, converts each window to a log-scaled spectrogram,
and serves (image_tensor, label) pairs to PyTorch.

The same `ecg_to_spectrogram` helper is used both for on-the-fly tensors and
for exporting 224x224 grayscale PNGs to disk (see `export_pngs`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import wfdb
from PIL import Image
from scipy.signal import spectrogram
from torch.utils.data import Dataset


# ----------------------------------------------------------------------------
# Spectrogram conversion (the provided helper, lightly generalized)
# ----------------------------------------------------------------------------
def ecg_to_spectrogram(signal, fs=360, size=(224, 224)) -> Image.Image:
    """Convert a 1-D ECG segment to a log-scaled, normalized grayscale image."""
    f, t, Sxx = spectrogram(signal, fs=fs, nperseg=64)
    Sxx_log = np.log1p(Sxx)  # log-scale for contrast
    denom = Sxx_log.max() - Sxx_log.min() + 1e-8
    Sxx_norm = (Sxx_log - Sxx_log.min()) / denom
    img = Image.fromarray((Sxx_norm * 255).astype(np.uint8))
    return img.resize(size)


# ----------------------------------------------------------------------------
# Label mapping
# ----------------------------------------------------------------------------
# AAMI-style grouping is common for FDA-relevant work, but we keep the raw
# beat symbols requested (N, V, A, ...) and let the caller decide the class set.
# Symbols not in `class_map` are skipped (e.g. non-beat annotations like '+').
DEFAULT_CLASS_MAP = {
    "N": 0,  # Normal
    "V": 1,  # Premature ventricular contraction
    "A": 2,  # Atrial premature beat
    "L": 3,  # Left bundle branch block
    "R": 4,  # Right bundle branch block
}


@dataclass
class BeatSample:
    """A single indexed window: which record, which sample to center on, label."""
    record_path: str
    center_sample: int
    label: int
    channel: int = 0


class ECGSpectrogramDataset(Dataset):
    """
    PyTorch Dataset of spectrogram windows around annotated beats.

    Parameters
    ----------
    record_paths : list of str
        Paths to WFDB records WITHOUT extension, e.g. "mit-bih/100".
        Each must have a matching annotation file (.atr by default).
    class_map : dict
        Maps annotation symbol -> integer class id. Symbols absent from the
        map are skipped.
    fs : int
        Sampling rate of the records (MIT-BIH is 360 Hz).
    window_seconds : float
        Window length in seconds (10 s as requested).
    channel : int
        Which lead/channel to use (0 = lead I / MLII for MIT-BIH).
    image_size : tuple
        Output spectrogram size in pixels.
    annotation_ext : str
        WFDB annotation extension ("atr" for MIT-BIH reference beats).
    transform : callable or None
        Optional torchvision-style transform applied to the PIL image.
        If None, a default ToTensor-equivalent (1-channel, [0,1]) is used.
    cache_signals : bool
        If True, keep each record's signal in memory after first read.
    """

    def __init__(
        self,
        record_paths: Sequence[str],
        class_map: dict | None = None,
        fs: int = 360,
        window_seconds: float = 10.0,
        channel: int = 0,
        image_size=(224, 224),
        annotation_ext: str = "atr",
        transform=None,
        cache_signals: bool = True,
    ):
        self.class_map = dict(class_map or DEFAULT_CLASS_MAP)
        self.fs = fs
        self.window_samples = int(round(window_seconds * fs))
        self.channel = channel
        self.image_size = image_size
        self.annotation_ext = annotation_ext
        self.transform = transform
        self.cache_signals = cache_signals

        self._signal_cache: dict[str, np.ndarray] = {}
        self.samples: list[BeatSample] = self._index_beats(record_paths)

    # -- indexing -----------------------------------------------------------
    def _index_beats(self, record_paths: Sequence[str]) -> list[BeatSample]:
        half = self.window_samples // 2
        samples: list[BeatSample] = []
        for path in record_paths:
            ann = wfdb.rdann(path, self.annotation_ext)
            siglen = wfdb.rdheader(path).sig_len
            for samp, sym in zip(ann.sample, ann.symbol):
                label = self.class_map.get(sym)
                if label is None:
                    continue
                # require a full window to exist around the beat
                if samp - half < 0 or samp + half > siglen:
                    continue
                samples.append(
                    BeatSample(
                        record_path=path,
                        center_sample=int(samp),
                        label=label,
                        channel=self.channel,
                    )
                )
        return samples

    # -- signal access (cached) ---------------------------------------------
    def _get_signal(self, record_path: str) -> np.ndarray:
        if record_path in self._signal_cache:
            return self._signal_cache[record_path]
        record = wfdb.rdrecord(record_path)
        sig = record.p_signal  # shape (n_samples, n_channels)
        if self.cache_signals:
            self._signal_cache[record_path] = sig
        return sig

    def _window_for(self, s: BeatSample) -> np.ndarray:
        sig = self._get_signal(s.record_path)
        half = self.window_samples // 2
        start = s.center_sample - half
        seg = sig[start : start + self.window_samples, s.channel]
        return np.asarray(seg, dtype=np.float64)

    # -- Dataset protocol ---------------------------------------------------
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        seg = self._window_for(s)
        img = ecg_to_spectrogram(seg, fs=self.fs, size=self.image_size)

        if self.transform is not None:
            tensor = self.transform(img)
        else:
            arr = np.asarray(img, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)

        return tensor, s.label

    # -- helpers for samplers / metrics -------------------------------------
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


# ----------------------------------------------------------------------------
# PNG export (offline preprocessing)
# ----------------------------------------------------------------------------
def export_pngs(dataset: ECGSpectrogramDataset, out_dir: str) -> str:
    """
    Write every window to a 224x224 grayscale PNG laid out as out_dir/<symbol>/*.png
    (ImageFolder-compatible). Returns out_dir.
    """
    names = dataset.class_names()
    for name in names:
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)

    for i, s in enumerate(dataset.samples):
        seg = dataset._window_for(s)
        img = ecg_to_spectrogram(seg, fs=dataset.fs, size=dataset.image_size)
        cls = names[s.label]
        rec = os.path.basename(s.record_path)
        img.convert("L").save(
            os.path.join(out_dir, cls, f"{rec}_{s.center_sample}_{i}.png")
        )
    return out_dir


if __name__ == "__main__":
    # quick smoke test on a single MIT-BIH record
    ds = ECGSpectrogramDataset(["mit-bih/100"])
    print(f"{len(ds)} windows indexed across classes {ds.class_names()}")
    x, y = ds[0]
    print("image tensor:", x.shape, x.dtype, "label:", y)
