"""
Patient-specific calibration: steady-state baseline -> arrhythmia deviation.

Reframes the task from cross-patient classification (which hits an inter-patient
ceiling, see JOURNAL.md) to per-patient anomaly detection:

  1. CALIBRATE on a patient's own Normal beats from the first half of their record
     ("record a clean baseline at setup").
  2. DETECT on the second half: flag beats that deviate from that personal baseline
     as arrhythmia / AFib onset.

Each patient is their own reference, so there is no cross-patient transfer and no
inter-patient generalization gap. No training, no GPU.

Features per beat:
  - morphology: the z-scored QRS waveform resampled to 32 points (captures PVC /
    ectopic shape change vs the patient's normal template)
  - rhythm: prev/next RR expressed as a RATIO to the patient's OWN median RR
    (≈1 when steady; irregular ratios are the AFib signature)

Baseline model: per-feature mean/std over calibration normals (diagonal Gaussian).
Anomaly score = RMS standardized deviation. Threshold = a high percentile of the
calibration scores, so each patient gets a personalized decision boundary.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import wfdb
from scipy.signal import resample
from sklearn.metrics import classification_report, confusion_matrix

from beat_dataset import BeatWaveformDataset
from train import DS1, DS2, _resolve

MORPH_LEN = 32


def patient_features(path: str):
    """Return (feats[N, 34], labels[N], times[N]) for one record."""
    ds = BeatWaveformDataset([path], channels=(0,))
    morph = np.empty((len(ds), MORPH_LEN), dtype=np.float32)
    prr = np.empty(len(ds), dtype=np.float32)
    nrr = np.empty(len(ds), dtype=np.float32)
    labels = np.empty(len(ds), dtype=np.int64)
    times = np.empty(len(ds), dtype=np.int64)
    for i in range(len(ds)):
        (wave, _rr), y = ds[i]
        morph[i] = resample(wave.numpy()[0], MORPH_LEN)
        s = ds.samples[i]
        prr[i], nrr[i] = s.prev_rr, s.next_rr
        labels[i] = y
        times[i] = s.center_sample
    return morph, prr, nrr, labels, times


def rr_variability(prr: np.ndarray, nrr: np.ndarray, med_rr: float, w: int = 8):
    """Sliding-window RR-variability features — the AFib signature that single
    prev/next RR ratios miss. Returns (N, 3): RMSSD/med, coeff-of-variation,
    |prev-next|/med, each measuring irregularity over the last w beats."""
    rr = prr.astype(np.float64)
    n = len(rr)
    rmssd = np.zeros(n)
    cv = np.zeros(n)
    for i in range(n):
        seg = rr[max(0, i - w + 1): i + 1]
        if len(seg) >= 2:
            d = np.diff(seg)
            rmssd[i] = np.sqrt(np.mean(d * d))
            cv[i] = seg.std() / (seg.mean() + 1e-6)
    irreg = np.abs(prr - nrr) / med_rr
    return np.stack([rmssd / med_rr, cv, irreg], axis=1)


def _block_score(feats, cal_mask, cols):
    """RMS standardized deviation over a feature block, then standardized again to
    the block's own calibration distribution (so blocks are comparable)."""
    sub = feats[:, cols]
    mu = sub[cal_mask].mean(axis=0)
    sd = sub[cal_mask].std(axis=0) + 1e-6
    z = (sub - mu) / sd
    s = np.sqrt((z ** 2).mean(axis=1))
    cm, cs = s[cal_mask].mean(), s[cal_mask].std() + 1e-9
    return (s - cm) / cs                       # per-block sigma above baseline


def score_patient(path: str, cal_frac: float = 0.5, min_cal: int = 50,
                  rr_var: bool = True, score_mode: str = "rms"):
    """Calibrate baseline on first-half normals; return the raw anomaly scores.

    Returns a dict with calibration scores and per-test-beat scores/truth/times,
    or None if the patient has too little clean baseline to calibrate. Kept free
    of any threshold so callers can sweep thresholds or standardize as needed.

    rr_var: add sliding-window RR-variability features (targets atrial/AFib).
    """
    siglen = wfdb.rdheader(path).sig_len
    split_t = siglen * cal_frac
    morph, prr, nrr, labels, times = patient_features(path)

    is_normal = labels == 0
    cal_mask = is_normal & (times < split_t)
    test_mask = times >= split_t
    if cal_mask.sum() < min_cal or test_mask.sum() == 0:
        return None

    # patient's own median RR -> rhythm ratios (1.0 == steady)
    med_rr = np.median(prr[cal_mask])
    med_rr = med_rr if med_rr > 0 else 0.8
    prr_ratio = prr / med_rr
    nrr_ratio = nrr / med_rr

    parts = [morph, prr_ratio[:, None], nrr_ratio[:, None]]
    if rr_var:
        parts.append(rr_variability(prr, nrr, med_rr))
    feats = np.concatenate(parts, axis=1)
    n_morph = morph.shape[1]
    morph_cols = np.arange(n_morph)
    rhythm_cols = np.arange(n_morph, feats.shape[1])

    if score_mode == "dual":
        # separate morphology vs rhythm channels; alarm if EITHER deviates.
        # Prevents the 32 morphology dims from diluting a pure-rhythm (atrial) event.
        sm = _block_score(feats, cal_mask, morph_cols)
        sr = _block_score(feats, cal_mask, rhythm_cols)
        score = np.maximum(sm, sr)
    else:
        mu = feats[cal_mask].mean(axis=0)
        sd = feats[cal_mask].std(axis=0) + 1e-6
        z = (feats - mu) / sd
        score = np.sqrt((z ** 2).mean(axis=1))  # RMS standardized deviation

    return {
        "cal_scores": score[cal_mask],
        "test_scores": score[test_mask],
        "y_true": (labels[test_mask] != 0).astype(int),
        "test_times": times[test_mask],
        "fs": BeatWaveformDataset([path]).fs if False else 360,
    }


def run_patient(path: str, cal_frac: float, pct: float, rr_var: bool = True,
                score_mode: str = "rms"):
    """Calibrate on first-half normals, score second-half beats. Returns
    (y_true_abnormal, y_pred_abnormal) for the test half, or None if too little
    calibration data."""
    s = score_patient(path, cal_frac, rr_var=rr_var, score_mode=score_mode)
    if s is None:
        return None
    thr = np.percentile(s["cal_scores"], pct)   # personalized threshold
    y_pred = (s["test_scores"] > thr).astype(int)
    return s["y_true"], y_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", default=DS1 + DS2,
                    help="Record ids/paths (default: all non-paced DS1+DS2).")
    ap.add_argument("--db-dir", default="mit-bih")
    ap.add_argument("--cal-frac", type=float, default=0.5,
                    help="Fraction of each record (by time) used for baseline calibration.")
    ap.add_argument("--pct", type=float, default=99.0,
                    help="Percentile of calibration scores used as the anomaly threshold.")
    ap.add_argument("--no-rr-var", action="store_true",
                    help="Disable RR-variability features (for A/B vs the atrial blind spot).")
    ap.add_argument("--score-mode", choices=["dual", "rms"], default="rms",
                    help="dual = separate morphology/rhythm channels, alarm if either "
                         "fires (avoids morphology diluting atrial events); rms = single pool.")
    args = ap.parse_args()
    rr_var = not args.no_rr_var

    records = _resolve(args.records, args.db_dir)
    all_true, all_pred = [], []
    per_patient = {}
    skipped = []

    for path in records:
        rec = path.split("/")[-1].split("\\")[-1]
        try:
            res = run_patient(path, args.cal_frac, args.pct, rr_var=rr_var,
                              score_mode=args.score_mode)
        except Exception as e:
            skipped.append((rec, repr(e)[:60]))
            continue
        if res is None:
            skipped.append((rec, "too few calibration normals"))
            continue
        yt, yp = res
        all_true.append(yt)
        all_pred.append(yp)
        n_abn = int(yt.sum())
        if n_abn:
            recall = float(((yp == 1) & (yt == 1)).sum() / n_abn)
            per_patient[rec] = (recall, n_abn)
        print(f"[{rec}] test beats={len(yt):5d} abnormal={n_abn:4d} "
              f"flagged={int(yp.sum()):4d}", flush=True)

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)

    print("\n=== Patient-specific anomaly detection (steady vs arrhythmia) ===")
    print(classification_report(
        y_true, y_pred, labels=[0, 1],
        target_names=["steady", "arrhythmia"], digits=4, zero_division=0))
    print("Confusion matrix (rows=true [steady,arrhythmia], cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    # per-patient arrhythmia recall distribution
    recalls = np.array([r for r, _ in per_patient.values()])
    print(f"\nPer-patient arrhythmia recall: median={np.median(recalls):.3f} "
          f"mean={recalls.mean():.3f} "
          f"(patients with >=1 arrhythmia: {len(recalls)})")
    worst = sorted(per_patient.items(), key=lambda kv: kv[1][0])[:5]
    print(f"RR-variability features: {'ON' if rr_var else 'OFF'} | score_mode={args.score_mode}")
    print("Worst-detected patients (recall, #abnormal):")
    for rec, (r, n) in worst:
        print(f"  {rec}: recall={r:.3f}  n={n}")
    print("Known atrial blind-spot patients:")
    for rec in ("222", "209", "202", "201", "219"):
        if rec in per_patient:
            r, n = per_patient[rec]
            print(f"  {rec}: recall={r:.3f}  n={n}")
    if skipped:
        print(f"\nSkipped {len(skipped)}: " +
              ", ".join(f"{r}({why})" for r, why in skipped[:8]))


if __name__ == "__main__":
    main()
