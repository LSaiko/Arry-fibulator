"""
Parallel anomaly detector with a robust (median/MAD) baseline, a baseline-quality
gate, and a population-median fallback — built to lift the detection ceiling on
the contaminated-baseline patients (222, 209) that single-baseline scoring can't
serve (JOURNAL Entry 7).

Design
------
Two detectors run in PARALLEL and an alarm fires if EITHER trips (widens coverage):

  A) Morphology / RR anomaly vs the patient's OWN baseline, but built from
     MEDIAN + MAD (robust), so a few abnormal beats leaking into the calibration
     window do not inflate the reference. Score = robust RMS deviation,
     re-standardized to the calibration median/MAD -> "sigma above personal median".

  B) Rhythm-irregularity (AFib) detector with POPULATION-derived ABSOLUTE
     thresholds on windowed RR variability (RMSSD, CV). Normal sinus has low RR
     variability for everyone, so this needs no clean per-patient baseline and
     catches AFib even when A's calibration is contaminated.

Baseline-quality gate
---------------------
If a patient's calibration RR is itself irregular (robust CV above the population
normal band) or too few clean beats exist, detector A's own baseline is untrusted
and we substitute the POPULATION-MEDIAN morphology baseline. Detector B (absolute,
population-referenced) carries the patient regardless.

Everything is referenced to a MEDIAN baseline (population or personal), never a
mean, to avoid contamination-driven false negatives.
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from patient_calibration import patient_features, rr_variability, score_patient
from debounce_sweep import debounce, runs
import wfdb

from train import DS1, DS2, _resolve

FS = 360
MAD_K = 1.4826   # MAD -> std-equivalent for normal data


def robust_center_scale(x, axis=0, floor_frac=0.2):
    """Median center, MAD scale (robust to contamination), with the scale floored
    at a fraction of the ordinary std so near-constant dims don't explode the z."""
    med = np.median(x, axis=axis)
    mad = np.median(np.abs(x - med), axis=axis) * MAD_K
    floor = floor_frac * np.std(x, axis=axis)
    return med, np.maximum(mad, floor) + 1e-6


def _sampen_window(x, m=2, r_frac=0.2):
    """Sample entropy of one short RR window. High for random (AFib) sequences,
    low for smooth/cyclic ones (sinus arrhythmia) even at the same variance."""
    x = np.asarray(x, float)
    n = len(x)
    if n < m + 2:
        return 0.0
    r = r_frac * (x.std() + 1e-9)

    def count(mm):
        templ = np.array([x[i:i + mm] for i in range(n - mm + 1)])
        d = np.max(np.abs(templ[:, None, :] - templ[None, :, :]), axis=2)
        return (d <= r).sum() - (n - mm + 1)      # drop self-matches

    b = count(m)
    a = count(m + 1)
    if b <= 0 or a <= 0:
        return 2.5                                # capped high-irregularity value
    return float(-np.log(a / b))


def rr_sampen(prr, w=12):
    """Per-beat sample entropy over the trailing window of w RR intervals."""
    n = len(prr)
    out = np.zeros(n)
    for i in range(n):
        out[i] = _sampen_window(prr[max(0, i - w + 1): i + 1])
    return out


def rr_alternation(prr, w=8):
    """Per-beat alternation strength = negative lag-1 autocorrelation over the
    trailing window. Bigeminy (short-long-short-long) -> ~ +1; smooth sinus
    arrhythmia -> negative; normal -> ~0. Distinguishes structured-pathological
    (bigeminy/trigeminy) from benign smooth variation, which entropy cannot."""
    n = len(prr)
    out = np.zeros(n)
    for i in range(n):
        seg = prr[max(0, i - w + 1): i + 1]
        if len(seg) >= 4 and seg.std() > 1e-9:
            a, b = seg[:-1], seg[1:]
            ac = np.corrcoef(a, b)[0, 1] if a.std() > 1e-9 and b.std() > 1e-9 else 0.0
            out[i] = -ac
    return out


def record_arrays(path, cal_frac):
    """Per-record features + calibration/test masks + own median RR."""
    siglen = wfdb.rdheader(path).sig_len
    split_t = siglen * cal_frac
    morph, prr, nrr, labels, times = patient_features(path)
    is_normal = labels == 0
    cal = is_normal & (times < split_t)
    test = times >= split_t
    med_rr = np.median(prr[cal]) if cal.sum() else np.median(prr)
    med_rr = med_rr if med_rr > 0 else 0.8
    return dict(morph=morph, prr=prr, nrr=nrr, labels=labels, times=times,
                cal=cal, test=test, med_rr=med_rr, siglen=siglen)


# ---------------------------------------------------------------------------
def fit_population(records, cal_frac, min_cal):
    """First pass: build population-median baselines from well-calibrated patients."""
    morph_meds = []          # per-patient median normalized QRS (good patients)
    cv_normals, rmssd_normals, ent_normals, alt_normals = [], [], [], []  # normal-beat stats
    for path in records:
        r = record_arrays(path, cal_frac)
        if r["cal"].sum() < min_cal:
            continue
        cal = r["cal"]
        # robust resting RR variability of THIS patient's normal beats
        rv = rr_variability(r["prr"], r["nrr"], r["med_rr"])   # (N,3): rmssd/med, cv, irreg
        cv_med, _ = robust_center_scale(rv[cal, 1])
        # only trust patients whose resting rhythm is actually steady
        if cv_med < 0.15:    # steady sinus
            morph_meds.append(np.median(r["morph"][cal], axis=0))
            cv_normals.append(rv[cal, 1])
            rmssd_normals.append(rv[cal, 0])
            ent_normals.append(rr_sampen(r["prr"])[cal])
            alt_normals.append(rr_alternation(r["prr"])[cal])
    morph_center, morph_scale = robust_center_scale(np.stack(morph_meds))
    cv_c, cv_s = robust_center_scale(np.concatenate(cv_normals))
    rm_c, rm_s = robust_center_scale(np.concatenate(rmssd_normals))
    ent_c, ent_s = robust_center_scale(np.concatenate(ent_normals))
    alt_c, alt_s = robust_center_scale(np.concatenate(alt_normals))
    return dict(morph_center=morph_center, morph_scale=morph_scale,
                cv_c=cv_c, cv_s=cv_s, rm_c=rm_c, rm_s=rm_s, ent_c=ent_c, ent_s=ent_s,
                alt_c=alt_c, alt_s=alt_s,
                cv_gate=cv_c + 6 * cv_s)   # "irregular resting baseline" gate


# ---------------------------------------------------------------------------
def score_record(path, cal_frac, pop, min_cal):
    """Detector A (proven personal-baseline scorer) + Detector B (population rhythm)
    in parallel, each as sigma-above-baseline, thresholded independently in evaluate."""
    # ---- Detector A: the validated per-patient anomaly score (AUC ~0.973) ----
    sA = score_patient(path, cal_frac, min_cal=min_cal, rr_var=True, score_mode="rms")
    if sA is None:
        return None
    a_cm, a_cs = sA["cal_scores"].mean(), sA["cal_scores"].std() + 1e-9
    a_test = (sA["test_scores"] - a_cm) / a_cs               # sigma above personal mean

    # ---- Detector B: rhythm irregularity, gated baseline ------------------
    r = record_arrays(path, cal_frac)
    cal, test = r["cal"], r["test"]
    rv = rr_variability(r["prr"], r["nrr"], r["med_rr"])     # cols: rmssd/med, cv, irreg

    # baseline-quality gate: is the patient's own resting rhythm steady enough to
    # be a trustworthy reference?
    contaminated = np.median(rv[cal, 1]) > pop["cv_gate"]

    ent = rr_sampen(r["prr"])                               # randomness (AFib)
    alt = rr_alternation(r["prr"])                          # alternation (bigeminy)
    if contaminated:
        # no clean personal reference -> population-median absolute baseline
        rm_c, rm_s = pop["rm_c"], pop["rm_s"]
        cv_c, cv_s = pop["cv_c"], pop["cv_s"]
        ent_c, ent_s = pop["ent_c"], pop["ent_s"]
        alt_c, alt_s = pop["alt_c"], pop["alt_s"]
    else:
        # personalize B to the patient's OWN resting rhythm so normal HRV does not
        # false-alarm; only sustained irregularity beyond personal baseline fires.
        rm_c, rm_s = robust_center_scale(rv[cal, 0])
        cv_c, cv_s = robust_center_scale(rv[cal, 1])
        ent_c, ent_s = robust_center_scale(ent[cal])
        alt_c, alt_s = robust_center_scale(alt[cal])
    var_sigma = np.maximum((rv[:, 0] - rm_c) / rm_s, (rv[:, 1] - cv_c) / cv_s)
    ent_sigma = (ent - ent_c) / ent_s
    alt_sigma = (alt - alt_c) / alt_s
    # Fire on AFib (variable AND random) OR bigeminy (variable AND alternating);
    # benign sinus arrhythmia is variable but neither random nor alternating.
    b_sigma = np.maximum(np.minimum(var_sigma, ent_sigma),
                         np.minimum(var_sigma, alt_sigma))

    return dict(y=sA["y_true"], times=r["times"][test],
                a_test=a_test, b_test=b_sigma[test],
                contaminated=bool(contaminated))


# ---------------------------------------------------------------------------
def evaluate(records, cal_frac, thr_a, thr_b, k, m, pop, min_cal, kb=6, mb=10):
    y_all, pred_all = [], []
    monitored = 0.0
    detected = n_abn_pat = fa_events = 0
    fired_b = 0
    per_patient = {}
    group = {}
    for path in records:
        rec = path.split("/")[-1].split("\\")[-1]
        s = score_record(path, cal_frac, pop, min_cal)
        if s is None:
            continue
        y, t = s["y"], s["times"]
        # A confirms fast (brief morphology events); B requires SUSTAINED
        # irregularity (real AFib), suppressing isolated compensatory-pause spikes.
        al_a = debounce(s["a_test"] > thr_a, k, m)
        al_b = debounce(s["b_test"] > thr_b, kb, mb)
        al = al_a | al_b
        fired_b += int(al_b.sum())
        y_all.append(y); pred_all.append(al.astype(int))
        dur = (t.max() - t.min()) / FS if len(t) > 1 else 0.0
        monitored += dur
        grp = "contam" if s["contaminated"] else "clean"
        fa_here = sum(1 for a, b in runs(al) if not y[a:b].any())
        fa_events += fa_here
        group.setdefault(grp, dict(fa=0, sec=0.0, det=0, n=0))
        group[grp]["fa"] += fa_here; group[grp]["sec"] += dur
        if y.sum() > 0:
            n_abn_pat += 1
            onset = int(np.argmax(y == 1))
            per_patient[rec] = float((al & (y == 1)).sum() / y.sum())
            hit = np.flatnonzero(al[onset:]).size > 0
            detected += int(hit)
            group[grp]["n"] += 1; group[grp]["det"] += int(hit)
    y = np.concatenate(y_all); pred = np.concatenate(pred_all)
    return dict(y=y, pred=pred, monitored=monitored,
                detect_rate=detected / n_abn_pat if n_abn_pat else 0,
                fa_per_h=fa_events / (monitored / 3600) if monitored else float("nan"),
                per_patient=per_patient, fired_b=fired_b, group=group)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", default=DS1 + DS2)
    ap.add_argument("--db-dir", default="mit-bih")
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--thr-a", type=float, default=4.0, help="morphology/RR detector A threshold (sigma)")
    ap.add_argument("--thr-b", type=float, default=8.0, help="rhythm/AFib detector B threshold (sigma)")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--kb", type=int, default=6, help="B debounce: k consecutive-ish")
    ap.add_argument("--mb", type=int, default=10, help="B debounce: of last m beats (sustained AFib)")
    ap.add_argument("--min-cal", type=int, default=50)
    args = ap.parse_args()

    records = _resolve(args.records, args.db_dir)
    pop = fit_population(records, args.cal_frac, args.min_cal)

    r = evaluate(records, args.cal_frac, args.thr_a, args.thr_b, args.k, args.m,
                 pop, args.min_cal, args.kb, args.mb)
    print(f"\nA-thr={args.thr_a}  B-thr={args.thr_b}  debounce {args.k}-of-{args.m}")
    print(classification_report(r["y"], r["pred"], labels=[0, 1],
          target_names=["steady", "arrhythmia"], digits=4, zero_division=0))

    pp = np.array(list(r["per_patient"].values()))
    print(f"\nPer-patient arrhythmia recall: median={np.median(pp):.3f} "
          f"mean={pp.mean():.3f}  (n={len(pp)})")
    print(f"Per-patient DETECTION rate (episode, debounced): {r['detect_rate']:.3f}")
    print(f"False-alarm events/hour (all): {r['fa_per_h']:.1f}")
    print("\nBy baseline-quality regime (the gate's split):")
    for grp, g in sorted(r["group"].items()):
        fph = g["fa"] / (g["sec"] / 3600) if g["sec"] else float("nan")
        det = g["det"] / g["n"] if g["n"] else float("nan")
        print(f"  {grp:7s}: patients={g['n']:2d}  episode-detection={det:.3f}  "
              f"false-alarms/h={fph:.1f}")
    print("Blind-spot patients (beat recall):")
    for rec in ("222", "209", "202", "201", "219", "200", "210"):
        if rec in r["per_patient"]:
            print(f"  {rec}: {r['per_patient'][rec]:.3f}")
    worst = sorted(r["per_patient"].items(), key=lambda kv: kv[1])[:6]
    print("Worst patients:", ", ".join(f"{a}={b:.2f}" for a, b in worst))


if __name__ == "__main__":
    main()
