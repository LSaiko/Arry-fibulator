"""
k-of-m debounced episode detection + re-sweep, for the ambulatory use-case.

Per-beat alarming fired ~494 false alarms/hour (Entry 5) — unusable in a moving
ambulance. Debouncing requires k of the last m beats to exceed the personal-baseline
threshold before an alarm is RAISED, collapsing isolated-beat noise into confirmed
episodes.

The alarm-fatigue metric here is false-alarm EVENTS per hour (how often the unit
beeps), not per-beat FP — an alarm that stays latched through an arrhythmia run is
one event, and what tires a crew is the number of times it goes off.

Metrics per (threshold, k, m):
  - sensitivity (beat coverage): abnormal beats falling inside an active alarm
  - specificity (beat): steady beats with no active alarm
  - false-alarm events / hour: alarm episodes that overlap NO true abnormal beat
  - detection latency: beats / seconds from first abnormal beat to alarm raise
  - detect rate: fraction of patients whose arrhythmia raised at least one alarm
"""

from __future__ import annotations

import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from roc_threshold_sweep import collect
from train import DS1, DS2, _resolve

FS = 360


def debounce(a: np.ndarray, k: int, m: int) -> np.ndarray:
    """Active-alarm state: True where >=k of the trailing m beats are abnormal."""
    ai = a.astype(int)
    if m == 1:
        return ai >= k
    csum = np.cumsum(np.insert(ai, 0, 0))        # csum[i] = sum(ai[:i])
    idx = np.arange(len(ai))
    win = csum[idx + 1] - csum[np.maximum(0, idx + 1 - m)]   # trailing-m sum
    return win >= k


def runs(active: np.ndarray):
    """Yield (start, end_exclusive) for each contiguous True run."""
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return
    splits = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[idx[0]], idx[splits + 1]])
    ends = np.concatenate([idx[splits], [idx[-1]]]) + 1
    for s, e in zip(starts, ends):
        yield s, e


def eval_config(patients, monitored_seconds, thr, k, m):
    tp = fn = tn = fp_beats = 0
    abn = stdy = 0
    fa_events = 0
    detected = 0
    n_with_abn = 0
    lat_beats, lat_sec = [], []

    for z, y, t in patients:
        a = z > thr
        al = debounce(a, k, m)
        abn += int(y.sum()); stdy += int((y == 0).sum())
        tp += int((al & (y == 1)).sum())
        fn += int((~al & (y == 1)).sum())
        tn += int((~al & (y == 0)).sum())
        fp_beats += int((al & (y == 0)).sum())

        # alarm episodes -> event-level true/false
        for s, e in runs(al):
            overlaps_abn = bool(y[s:e].any())
            if not overlaps_abn:
                fa_events += 1

        # detection + latency (patients that actually have an arrhythmia)
        if y.sum() > 0:
            n_with_abn += 1
            onset = int(np.argmax(y == 1))
            raised = np.flatnonzero(al[onset:])
            if len(raised):
                detected += 1
                first = onset + int(raised[0])
                lat_beats.append(first - onset)
                lat_sec.append((t[first] - t[onset]) / FS)

    sens = tp / abn if abn else 0.0
    spec = tn / stdy if stdy else 0.0
    fa_per_h = fa_events / (monitored_seconds / 3600) if monitored_seconds else float("nan")
    med_lat_b = float(np.median(lat_beats)) if lat_beats else float("nan")
    med_lat_s = float(np.median(lat_sec)) if lat_sec else float("nan")
    return dict(sens=sens, spec=spec, fa_per_h=fa_per_h,
                med_lat_beats=med_lat_b, med_lat_sec=med_lat_s,
                detect_rate=detected / n_with_abn if n_with_abn else 0.0)


def thr_for_detect(patients, monitored_seconds, k, m, target, grid):
    """Highest threshold (fewest alarms) that still detects >=target of arrhythmia
    patients. Detection (per-patient: did the sustained event raise any alarm) is
    the right sensitivity for an episode alarm — isolated benign ectopics are
    intentionally filtered by debouncing, so beat-coverage understates usefulness."""
    best = None
    for thr in grid:
        r = eval_config(patients, monitored_seconds, thr, k, m)
        if r["detect_rate"] >= target:
            best = (thr, r)        # grid ascending -> last qualifying = highest thr
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", default=DS1 + DS2)
    ap.add_argument("--db-dir", default="mit-bih")
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--target-detect", type=float, default=0.90,
                    help="Per-patient arrhythmia detection rate to hold across configs.")
    args = ap.parse_args()

    records = _resolve(args.records, args.db_dir)
    z, y, monitored_seconds, patients, used = collect(records, args.cal_frac)
    print(f"Pooled {len(y)} test beats, {used} patients, "
          f"{monitored_seconds/3600:.1f} h, abnormal={int(y.sum())}")

    grid = np.linspace(0.5, 12.0, 160)

    configs = [(1, 1), (2, 4), (3, 5), (4, 6), (5, 8)]
    print(f"\n=== Debounce comparison at matched detection >= {args.target_detect:.2f} "
          f"of arrhythmia patients ===")
    print(f"{'k-of-m':>8} {'thr':>5} {'detect%':>8} {'FA_events/h':>11} "
          f"{'latency(beats/s)':>18} {'beat_spec':>9}")
    sweep_curves = {}
    for k, m in configs:
        found = thr_for_detect(patients, monitored_seconds, k, m, args.target_detect, grid)
        if found is None:
            print(f"{f'{k}/{m}':>8}  -- target detection unreachable --")
            continue
        thr, r = found
        lat = f"{r['med_lat_beats']:.0f}/{r['med_lat_sec']:.1f}s"
        print(f"{f'{k}/{m}':>8} {thr:>5.2f} {100*r['detect_rate']:>7.1f}% "
              f"{r['fa_per_h']:>11.1f} {lat:>18} {r['spec']:>9.3f}")
        # build a detection-rate vs FA/hour curve for plotting
        det_list, fa_list = [], []
        for thr2 in grid:
            rr = eval_config(patients, monitored_seconds, thr2, k, m)
            det_list.append(rr["detect_rate"]); fa_list.append(rr["fa_per_h"])
        sweep_curves[(k, m)] = (np.array(fa_list), np.array(det_list))

    # Detailed threshold sweep for the recommended config
    rk, rm = 3, 5
    print(f"\n=== Threshold sweep for recommended {rk}-of-{rm} ===")
    print(f"{'thr':>5} {'sens':>6} {'spec':>6} {'FA_events/h':>11} {'latency(s)':>10} {'detect%':>8}")
    for thr in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0):
        r = eval_config(patients, monitored_seconds, thr, rk, rm)
        print(f"{thr:>5.1f} {r['sens']:>6.3f} {r['spec']:>6.3f} {r['fa_per_h']:>11.1f} "
              f"{r['med_lat_sec']:>10.1f} {100*r['detect_rate']:>7.1f}%")

    # Plot: sensitivity vs false-alarm events/hour for each config
    plt.figure(figsize=(7, 5))
    for (k, m), (fa, det) in sweep_curves.items():
        order = np.argsort(fa)
        plt.plot(fa[order], det[order], lw=2, label=f"{k}-of-{m}")
    plt.xlabel("False-alarm events / hour")
    plt.ylabel("Per-patient arrhythmia detection rate")
    plt.title("Debouncing: episode detection vs alarm rate")
    plt.xlim(0, 200)
    plt.legend(title="k-of-m")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("debounce_tradeoff.png", dpi=120)
    print("\nSaved -> debounce_tradeoff.png")


if __name__ == "__main__":
    main()
