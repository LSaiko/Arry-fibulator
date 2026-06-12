"""
Precompute spectrogram PNGs once, so training does not recompute scipy
spectrograms every epoch (the main reason the GPU was starved at <10% util).

Exports an ImageFolder-compatible tree:
    <out>/train/<class>/*.png   (from DS1 records)
    <out>/test/<class>/*.png    (from DS2 records)

Because ECGSpectrogramDataset.export_pngs creates a subdirectory for EVERY
class in the class map (even ones with no samples in this split), both train/
and test/ contain the same sorted set of class folders -> torchvision
ImageFolder assigns identical class_to_idx to both. No label drift.
"""

from __future__ import annotations

import argparse
import os
import time

from ecg_dataset import ECGSpectrogramDataset, export_pngs
from train import DS1, DS2, _resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", default="mit-bih")
    ap.add_argument("--out", default="spectrograms")
    ap.add_argument("--train-records", nargs="+", default=DS1)
    ap.add_argument("--test-records", nargs="+", default=DS2)
    args = ap.parse_args()

    for split, recs in (("train", args.train_records), ("test", args.test_records)):
        paths = _resolve(recs, args.db_dir)
        ds = ECGSpectrogramDataset(paths)
        t0 = time.time()
        out = os.path.join(args.out, split)
        export_pngs(ds, out)
        print(f"[{split}] {len(ds)} PNGs -> {out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
