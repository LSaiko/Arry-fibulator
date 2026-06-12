"""
ROC / threshold sweep for the patient-specific anomaly detector, tuned for the
PRE-HOSPITAL (ambulatory) use-case:

  * High sensitivity for life-threatening deviation is the priority — a missed
    onset en route is the costly error.
  * False alarms are measured as a RATE PER HOUR of monitoring (alarm fatigue
    matters when paramedics are mid-procedure), not just FPR.
  * "Act fast on as little data as possible": a calibration-size sweep shows how
    short a baseline window we can take before detection quality collapses —
    relevant because transport is short and the patient may already be unstable.
  * Detection latency: beats / seconds from the first abnormal beat to the first
    alarm, at the chosen operating point.

Decision variable: each beat's anomaly score standardized to the patient's OWN
calibration distribution (z = (score - cal_mean) / cal_std), so a single global
threshold means "k sigma above this patient's personal baseline" — personalized
yet poolable into one ROC.
"""

from __future__ import annotations

import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve

from patient_calibration import score_patient
from train import DS1, DS2, _resolve

FS = 360


def collect(records, cal_frac):
    """Pool per-patient standardized scores. Returns z, y, and bookkeeping for
    rate/latency metrics."""
    z_all, y_all = [], []
    monitored_seconds = 0.0
    # per-patient latency inputs at eval time
    patients = []
    used = 0
    for path in records:
        s = score_patient(path, cal_frac)
        if s is None:
            continue
        used += 1
        cm, cs = s["cal_scores"].mean(), s["cal_scores"].std() + 1e-9
        z = (s["test_scores"] - cm) / cs
        y = s["y_true"]
        z_all.append(z)
        y_all.append(y)
        t = s["test_times"]
        monitored_seconds += (t.max() - t.min()) / FS if len(t) > 1 else 0.0
        patients.append((z, y, t))
    return (np.concatenate(z_all), np.concatenate(y_all),
            monitored_seconds, patients, used)


def alarms_per_hour(z, y, thr, monitored_seconds):
    fp = int(((z > thr) & (y == 0)).sum())
    hours = monitored_seconds / 3600.0
    return fp / hours if hours > 0 else float("nan")


def latency_beats(patients, thr):
    """Median beats & seconds from first true-abnormal to first alarm at/after it,
    over patients that have abnormal beats in the test window."""
    lat_beats, lat_sec = [], []
    for z, y, t in patients:
        if y.sum() == 0:
            continue
        onset = np.argmax(y == 1)                 # first abnormal index
        alarms = np.where(z[onset:] > thr)[0]
        if len(alarms) == 0:
            continue                              # never detected for this patient
        first = onset + alarms[0]
        lat_beats.append(first - onset)
        lat_sec.append((t[first] - t[onset]) / FS)
    if not lat_beats:
        return None
    return (float(np.median(lat_beats)), float(np.median(lat_sec)), len(lat_beats))


def recall_at_specificity(fpr, tpr, target_spec):
    """Max TPR achievable while specificity >= target (i.e. fpr <= 1-target)."""
    ok = fpr <= (1 - target_spec)
    return tpr[ok].max() if ok.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", default=DS1 + DS2)
    ap.add_argument("--db-dir", default="mit-bih")
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--target-recall", type=float, default=0.95,
                    help="Life-threatening-bias sensitivity to hit at the main operating point.")
    ap.add_argument("--max-fp-per-hour", type=float, default=30.0,
                    help="Alarm-fatigue budget for the low-alarm operating point.")
    args = ap.parse_args()

    records = _resolve(args.records, args.db_dir)
    z, y, monitored_seconds, patients, used = collect(records, args.cal_frac)
    print(f"Pooled {len(y)} test beats from {used} patients | "
          f"abnormal={int(y.sum())} | monitored={monitored_seconds/3600:.1f} h")

    fpr, tpr, thr = roc_curve(y, z)
    roc_auc = auc(fpr, tpr)
    prec, rec, pthr = precision_recall_curve(y, z)
    pr_auc = auc(rec, prec)
    print(f"\nROC AUC = {roc_auc:.4f}   PR AUC = {pr_auc:.4f}")

    # ---- Operating points -------------------------------------------------
    def report(name, t):
        pred = z > t
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
        sens = tp / (tp + fn) if tp + fn else 0
        spec = tn / (tn + fp) if tn + fp else 0
        ppv = tp / (tp + fp) if tp + fp else 0
        fph = alarms_per_hour(z, y, t, monitored_seconds)
        lat = latency_beats(patients, t)
        latstr = (f"{lat[0]:.0f} beats / {lat[1]:.1f}s (n={lat[2]})"
                  if lat else "n/a")
        print(f"\n[{name}]  z*={t:.2f}")
        print(f"   sensitivity={sens:.3f}  specificity={spec:.3f}  PPV={ppv:.3f}")
        print(f"   false alarms/hour={fph:.1f}   median detection latency={latstr}")

    # 1) life-threatening bias: lowest threshold reaching target recall
    idx = np.where(tpr >= args.target_recall)[0]
    t_sens = thr[idx[0]] if len(idx) else thr[-1]
    report(f"High-sensitivity (recall>={args.target_recall:.2f})", t_sens)

    # 2) Youden's J (balanced)
    j = tpr - fpr
    report("Balanced (Youden J)", thr[np.argmax(j)])

    # 3) alarm-budget: highest sensitivity within FP/hour budget
    beats_per_hour = len(y) / (monitored_seconds / 3600) if monitored_seconds else 4500
    # search thresholds for the one whose FP/hr <= budget with max sensitivity
    cand = sorted(set(np.round(thr, 3)))
    best_t, best_sens = thr[-1], -1
    for t in cand:
        if alarms_per_hour(z, y, t, monitored_seconds) <= args.max_fp_per_hour:
            pred = z > t
            sens = (pred & (y == 1)).sum() / max(1, (y == 1).sum())
            if sens > best_sens:
                best_sens, best_t = sens, t
    report(f"Low-alarm (<= {args.max_fp_per_hour:.0f} FP/h)", best_t)

    # ---- Calibration-size sweep (early detection) -------------------------
    print("\n=== Calibration-size sweep (how little baseline is enough) ===")
    print(f"{'cal_frac':>8} {'patients':>9} {'ROC_AUC':>8} {'recall@95spec':>14}")
    for cf in (0.1, 0.2, 0.3, 0.5):
        zc, yc, _, _, uc = collect(records, cf)
        f2, t2, _ = roc_curve(yc, zc)
        print(f"{cf:>8.1f} {uc:>9d} {auc(f2, t2):>8.4f} "
              f"{recall_at_specificity(f2, t2, 0.95):>14.3f}")

    # ---- Plots ------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(fpr, tpr, lw=2, label=f"AUC={roc_auc:.3f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set(xlabel="False positive rate", ylabel="Sensitivity (TPR)",
              title="ROC — steady vs arrhythmia (per-patient calibrated)")
    ax[0].legend(loc="lower right")
    ax[1].plot(rec, prec, lw=2, label=f"AUC={pr_auc:.3f}")
    ax[1].set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)",
              title="Precision–Recall")
    ax[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig("roc_pr_curves.png", dpi=120)
    print("\nSaved curves -> roc_pr_curves.png")


if __name__ == "__main__":
    main()
