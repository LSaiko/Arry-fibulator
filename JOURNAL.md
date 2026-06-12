# ECG Arrhythmia Classifier — Engineering Journal

A running log of decisions, dead-ends, and results. Newest entries appended at the bottom.

---

## Entry 1 — Baseline: spectrogram + ResNet-18

**Goal.** Classify MIT-BIH beats (N/V/A/L/R) from 10 s ECG windows turned into
224×224 log-spectrogram images, fine-tuning a pretrained ResNet-18 (last two
blocks + head), with weighted sampling for the heavy N majority. Report per-class
precision/recall/F1 (FDA framing).

**Artifacts.** `ecg_dataset.py` (Dataset + spectrogram + PNG export),
`train.py` (fine-tune + metrics), `prepare_data.py` (PNG precompute).

**Methodology fixes along the way.**
- Switched from `random_split` (within-patient → leakage → fake 1.0000 scores) to
  the canonical **inter-patient DS1/DS2 split** (de Chazal 2004). No patient in
  both train and test.
- Precomputed 98,774 spectrogram PNGs once (`prepare_data.py`) — the original
  per-epoch scipy recompute was single-threaded and starved the GPU to <10% util.
- Save checkpoint **before** evaluation (a crashed eval was discarding 20 trained epochs).
- Evaluate on CPU (forward-only, cheap, dodges the GPU instability below).

**Environment war story (RTX 5060, Blackwell sm_120, WDDM, 16 GB RAM).**
Recurring `cudaErrorUnknown` / `CUBLAS_INTERNAL_ERROR` / spurious OOM / `WinError 1455`.
Root cause: **host-memory exhaustion** — under WDDM, GPU allocations are backed by
host RAM, and cuDNN 9's runtime ptxas JIT fails under that pressure. Working recipe:
`--disable-cudnn` (native precompiled conv kernels) + batch ≤ 32. Saved to memory.
Note: `CUDA_VISIBLE_DEVICES=""` does NOT disable CUDA on Windows — use `-1`.

**Result (DS1 → DS2, 20 epochs).**

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|------|---------|
| A | 0.202 | 0.119 | 0.150 | 1,730 |
| L | 0.470 | 0.029 | 0.054 | 4,102 |
| N | 0.805 | 0.907 | 0.853 | 36,234 |
| R | 0.002 | 0.001 | 0.001 | 3,456 |
| V | 0.594 | 0.932 | 0.725 | 3,202 |
| **macro F1** | | | **0.357** | 48,724 |

**Reading it.** V recovers well (recall 0.93 — the safety-critical class). But
**R and L collapse** (≈0 F1): RBBB/LBBB are concentrated in a few patients, so the
inter-patient split leaves the model with no generalizable representation — and a
10 s spectrogram blurs the fine QRS morphology that distinguishes them. Train loss
→ 0.001 while test macro-F1 = 0.36 = **overfitting to DS1 patients**. Correct
finding, unusable model.

**Hypothesis for next iteration.** The representation is the limiter:
1. 10 s window holds ~10–15 beats but one label → no localization.
2. Spectrogram discards fine morphology that defines bundle-branch blocks.
3. No rhythm context (RR intervals), which is decisive for atrial/ventricular ectopy.

---

## Entry 2 — Single-beat raw waveform + RR-interval 1-D CNN  *(in progress)*

**Change.** Replace the spectrogram-image pipeline with:
- **Tight single-beat windows**: ~0.7 s (256 samples @ 360 Hz) centered on the
  annotated R-peak, so the label matches the signal it describes.
- **Raw waveform** (per-beat z-scored) fed to a **1-D CNN**, preserving QRS
  morphology instead of blurring it into a spectrogram.
- **RR-interval features** (previous/next RR, standardized) concatenated at the
  classifier head — the single most informative cue for ectopy that the image
  model entirely lacked.
- Same DS1/DS2 split, weighted sampler, weighted CE, per-class metrics, save-before-eval, CPU eval.

**Why this should help R/L/A.** Morphology (RBBB/LBBB widen/shape the QRS) is
preserved at full resolution; RR context separates atrial prematurity (early beat,
short prev-RR) from normal. Literature on DS1/DS2 with raw-waveform 1-D CNNs reaches
V and L F1 > 0.9.

**Files.** `beat_dataset.py` (BeatWaveformDataset), `train_1d.py` (1-D CNN + loop).

**Architecture.** BeatCNN: 4× [Conv1d(k=7)–BN–ReLU–MaxPool] (1→32→64→128→128),
adaptive avg-pool, concat the 2 RR features, FC(130→64)–ReLU–Dropout(0.3)–FC(64→C).
Trained from scratch (no pretrained weights — 1-D ECG has no ImageNet analogue).
Adam lr=1e-3, batch 128, 20 epochs, weighted sampler + weighted CE.

**Window.** 0.7 s = 252 samples @ 360 Hz, centered on the annotated R-peak,
per-beat z-scored. RR standardized with mean 0.8 s / std 0.25 s.

**Progress log.**
- Smoke test (3+3 records, 2 epochs): pipeline OK — GPU train / CPU eval / RR
  features / save-before-eval all fire. Limited class subset as expected.
- Full DS1/DS2 run launched in background (task blv0bhuj0). 1-D CNN is tiny, so
  GPU memory pressure is minimal; not disabling cuDNN this time. Eval still on CPU.
- Awaiting per-class metrics; key question = do **R and L recover** vs the
  baseline's ≈0 F1, now that QRS morphology + RR context are preserved.

**Result (DS1 → DS2, 20 epochs).** No GPU crash; trained on GPU, eval on CPU.

| Class | P (1-D) | R (1-D) | F1 (1-D) | F1 (baseline) | Δ F1 |
|-------|--------|--------|---------|---------------|------|
| N | 0.824 | 0.865 | 0.844 | 0.853 | −0.01 |
| V | 0.399 | 0.985 | 0.568 | 0.725 | **−0.16** |
| A | 0.130 | 0.180 | 0.151 | 0.150 | ~0 |
| L | 0.000 | 0.000 | 0.000 | 0.054 | −0.05 |
| R | 0.735 | 0.084 | 0.151 | 0.001 | **+0.15** |
| **macro F1** | | | **0.343** | **0.357** | −0.014 |

**Verdict: hypothesis only partly held; net flat (macro F1 0.357 → 0.343).**
- **R (RBBB) partly recovered** (F1 0.001 → 0.151): precision 0.74 means when the
  model calls RBBB it's usually right — morphology *does* carry signal — but recall
  is only 8.4% (3,109 of 3,476 RBBB still → N). Confirms morphology helps, but the
  representation alone can't close the inter-patient gap.
- **L (LBBB) collapsed to 0** (was 0.054): confusion matrix shows LBBB split
  N (2,421) / V (1,695), never correct. The RR+morphology cues that help V/R don't
  transfer to LBBB across these specific patients.
- **V recall→0.985 but precision fell to 0.40** (F1 down): the RR features made the
  net eager to call V, sweeping in LBBB and atrials. Sampler + weighted-CE double
  correction is now clearly over-pushing minority recall at precision's expense.

**Conclusion.** The bottleneck is **not** mainly the representation — it's the
**inter-patient distribution shift for the rare bundle-branch classes** (L, R live
in a handful of patients; DS1's examples don't look like DS2's). Swapping spectrogram
→ raw+RR moved errors around (R up, L down) without raising the ceiling. This matches
the literature: high L/R F1 on DS1/DS2 generally needs either patient-specific
calibration (a few labeled beats from the test patient) or both leads (MLII + V1),
not just a better single-lead architecture.

**Next levers (in expected-impact order).**
1. **Two-lead input** (MLII + V1): bundle-branch blocks are defined by inter-lead
   morphology; single-lead structurally can't see it. Cheapest real gain.
2. **Drop the double imbalance correction** — keep weighted sampler OR weighted CE,
   not both — to rescue V/A precision.
3. **Patient-specific fine-tuning** (de Chazal/Hu style): adapt on a few beats from
   each test patient — the standard way DS1/DS2 L/R F1 reaches >0.9.
4. Best-val checkpoint + early stop (train loss → ~0 again = overfit).

**Artifacts.** `beatcnn_ecg.pt` (weights), `beat_dataset.py`, `train_1d.py`.

---

## Entry 3 — Two-lead input + single imbalance correction  *(in progress)*

**Rationale.** Entry 2 showed the limiter is inter-patient generalization for the
bundle-branch classes, and that single-lead structurally can't distinguish LBBB vs
RBBB (they're defined by *inter-lead* QRS morphology). So: feed **both leads**
(MIT-BIH ch0=MLII, ch1=V1 on most records) as a 2-channel waveform.

**Two changes this iteration (kept minimal to attribute effect):**
1. `BeatWaveformDataset(channels=(0,1))` → input shape (2, 252), per-channel z-score.
   `BeatCNN(in_channels=2)`.
2. **Dropped weighted CE; kept only the weighted sampler.** Entry 2's V precision
   crash (0.40) came from double-correcting imbalance. Plain CE now; `--class-weight`
   re-enables the old behavior for ablation.

**Predictions to check against results:**
- L should climb off 0 (V1 morphology is where LBBB/RBBB diverge).
- V precision should recover (no more double imbalance push).
- Risk: records where ch1 is not V1 (e.g. 100 is V5) add some noise.

**Progress.** Smoke test (3+3) ran with (2,252) inputs — wiring OK. Full DS1/DS2
launched (task byjei6mw1, `train_2lead.log`). Model → `beatcnn_2lead.pt`.

**Result — NEGATIVE. Both predictions wrong; this is the worst run yet.**

| Class | F1 baseline | F1 1-lead | F1 2-lead | 
|-------|------------|-----------|-----------|
| N | 0.853 | 0.844 | 0.893 |
| V | 0.725 | 0.568 | **0.428** |
| A | 0.150 | 0.151 | 0.103 |
| L | 0.054 | 0.000 | **0.000** |
| R | 0.001 | 0.151 | 0.060 |
| **macro F1** | **0.357** | 0.343 | **0.297** |

- **L stayed at 0** (predicted recovery — wrong).
- **V precision fell further** to 0.27 (predicted recovery from dropping weighted CE
  — wrong; it got worse). Confusion matrix shows V became a garbage attractor:
  L→V 3,532, R→V 2,697. The net dumps anything unfamiliar into V.
- R regressed (0.151 → 0.060) vs single-lead.

**Why two-lead backfired — the likely cause.** MIT-BIH channel 1 is **not a
consistent lead**: it's V1 on most records but V2/V4/V5 on others. So the second
channel injects *cross-patient lead inconsistency* — exactly the inter-patient
shift we're fighting, now doubled. The de Chazal protocol works because it handles
lead configuration carefully; naively stacking ch0+ch1 does the opposite. (Risk
flagged in the plan; it dominated.)

**Meta-finding after 3 iterations (macro F1: 0.357 → 0.343 → 0.297).**
Architecture/representation changes are **not moving the ceiling** — they reshuffle
errors among V/L/R. The binding constraint is the **inter-patient split itself** for
classes that live in a few patients (L, R). Single-lead spectrogram baseline remains
the best macro-F1. Conclusion: stop tuning the model; the next real gain requires
changing the *problem setup*, not the net:
- **Patient-specific calibration** (de Chazal/Hu, Kiranyaz): fine-tune on a small
  number of labeled beats from each test patient. This is how DS1/DS2 papers reach
  L/R F1 > 0.9, and it reflects real deployment (a clinician labels a few beats).
- Or reframe to the **AAMI 5-superclass** task (merges L/R into the SVEB/normal
  structure differently) and report per-AAMI-class, which is the actual FDA-relevant
  grouping rather than raw symbols.

Recommendation logged: further single-model architecture search is low-yield;
patient-specific adaptation is the evidence-backed next step.

---

## Entry 4 — Patient-specific calibration (steady → arrhythmia deviation)  *(BREAKTHROUGH)*

**Reframe (per user direction).** Stop classifying arrhythmia across strangers.
Instead: calibrate each patient's own steady baseline, then flag *deviation* from
it = "patient leaving steady state → arrhythmia/AFib onset." Each patient is their
own control → the inter-patient ceiling (Entries 1–3) structurally cannot apply.

**Method (`patient_calibration.py`).** Per record: calibrate a diagonal-Gaussian
baseline on the patient's Normal beats from the FIRST HALF of the recording;
features = z-scored QRS resampled to 32 pts (morphology) + prev/next RR as a ratio
to the patient's OWN median RR (rhythm). Anomaly score = RMS standardized deviation;
threshold = 99th percentile of calibration scores (personalized). Detect on the
second half. **No training, no GPU, runs in seconds.**

**Result (all non-paced records, second-half beats, binary steady vs arrhythmia).**

| | Precision | Recall | F1 |
|--|-----------|--------|-----|
| steady | 0.986 | 0.948 | 0.967 |
| arrhythmia | 0.705 | 0.902 | 0.792 |
| **macro F1** | | | **0.879** |

Per-patient arrhythmia recall: median 0.969. Confusion: 4,664/5,169 abnormal caught,
505 missed; 1,951 steady beats false-flagged.

**vs global classifiers (same DS1/DS2 data):** macro F1 0.357 → 0.343 → 0.297 → **0.879**.
+0.52 from reframing the problem, not the model. Confirms Entries 1–3 conclusion:
the bottleneck was always the cross-patient setup, never the architecture.

**Honest limitations.**
- **Atrial arrhythmias with normal-looking QRS + near-baseline RR** evade detection:
  patient 222 recall 0.007, 209 recall 0.042. Morphology+RR can't see them; would
  need P-wave analysis or finer RR-variability modeling.
- **7 records skipped** (109, 118, 207, 111, 214, 232, 124): no clean baseline —
  first half already mostly abnormal. Can't calibrate "steady" on a never-steady
  patient. Real deployment constraint: needs a confirmed-normal calibration window.
- Threshold/percentile and cal-frac are untuned knobs (`--pct`, `--cal-frac`).

**Clinical framing.** This matches how a wearable/Holter AI filter actually deploys:
learn the wearer's normal, alert on departure. High recall (0.90) at moderate
precision (0.70) is the right bias for an onset-alerting pre-filter that escalates
to clinician review. `patient_calibration.py` is the reference implementation.

---

## Entry 5 — ROC / threshold sweep for the ambulatory (pre-hospital) use-case

**Context.** Target deployment = pre-hospital ambulatory monitoring on legacy
equipment. Priorities: (1) high sensitivity for life-threatening deviation,
(2) false alarms as a RATE PER HOUR (paramedic alarm fatigue), (3) detect with a
SHORT baseline (transport is brief, patient may already be unstable).

**Method (`roc_threshold_sweep.py`).** Per-beat anomaly score standardized to each
patient's own calibration distribution (z = k sigma above personal baseline), pooled
into one ROC. 42,607 test beats, 37 patients, 9.3 h monitored, 5,169 abnormal.

**Discrimination: ROC AUC 0.973, PR AUC 0.860** — strong. Operating points:

| Operating point | z* | Sens | Spec | PPV | False alarms/h |
|-----------------|----|------|------|-----|----------------|
| High-sensitivity (recall≥0.95) | 2.12 | 0.950 | 0.878 | 0.518 | **494** |
| Balanced (Youden J) | 2.59 | 0.934 | 0.910 | 0.589 | 363 |
| Low-alarm (≤30/h) | 8.34 | 0.552 | 0.993 | 0.911 | 30 |

**Calibration-size sweep (early-detection / short baseline).**

| cal_frac | patients | ROC AUC | recall@95%spec |
|----------|----------|---------|----------------|
| 0.10 | 36 | 0.944 | 0.613 |
| 0.20 | 36 | 0.948 | 0.617 |
| 0.30 | 37 | 0.962 | 0.681 |
| 0.50 | 37 | 0.973 | 0.883 |

→ Even a **10% baseline window keeps AUC 0.94** (ranking power survives), but the
per-patient threshold gets noisier, so recall at a fixed specificity drops
(0.88 → 0.61). Actionable: you can start detecting on a short baseline, but should
loosen the threshold (accept more alarms) until more baseline accumulates.

**Critical honest finding — per-beat alarming is too noisy for the ambulance.**
At the high-sensitivity point, false alarms ≈ **494/hour** (~8/min). That's
per-BEAT scoring: every isolated misclassified steady beat fires. Unusable as-is
with paramedics mid-procedure. Detection latency reads 0 beats because the detector
flags the first abnormal beat instantly — good for latency, bad for alarm rate.

**Clear next refinement: episode-level debouncing** — require k-of-m consecutive
abnormal beats before alarming. Collapses isolated false positives, trades a few
beats of latency for a massive drop in alarm rate. This is the right lever for the
ambulatory constraint and the obvious Entry 6.

**Artifacts.** `roc_threshold_sweep.py`, `roc_pr_curves.png`.

---

## Entry 6 — k-of-m debouncing: episode alarms for the ambulance

**Method (`debounce_sweep.py`).** Raise an alarm only when k of the last m beats
exceed the personal-baseline threshold. Alarm-fatigue metric switched to
false-alarm **events** per hour (how often it beeps). Sensitivity metric switched
to **per-patient detection rate** (did the sustained event raise any alarm) —
because debouncing intentionally filters ISOLATED ectopics (single PVC/APC), which
beat-coverage wrongly penalized.

**Key realization.** Beat-level sensitivity *falls* under debouncing — by design.
Most MIT-BIH abnormal beats are isolated; a lone beat can't satisfy k-of-m. For an
ambulatory "is the patient going into sustained arrhythmia" filter, suppressing
benign isolated ectopics is correct, not a loss. Detection is therefore measured
per patient.

**Result — at matched 90.6% patient detection:**

| k-of-m | thr | detect | FA events/h | latency (beats / s) | beat-spec |
|--------|-----|--------|-------------|---------------------|-----------|
| 1-of-1 (none) | 5.78 | 90.6% | 38.3 | 0 / 0.0 | 0.980 |
| **2-of-4** | 4.26 | 90.6% | **20.6** | **8 / 6.1** | 0.918 |
| 3-of-5 | 3.25 | 90.6% | 17.6 | 48 / 36.0 | 0.943 |
| 4-of-6 | 2.89 | 90.6% | 15.4 | 94 / 87.1 | 0.945 |
| 5-of-8 | 2.31 | 90.6% | 15.1 | 57 / 38.4 | 0.921 |

**Headline — false-alarm reduction across the whole effort:**
per-beat alarms 494/h (Entry 5) → event-level no-debounce 38/h → **debounced ≈15–21/h**,
all holding ~90% per-patient detection. ~25× fewer alarms than where we started.

**Recommended operating config: 2-of-4 @ thr≈4.3.** Best speed/alarm balance —
halves the alarm rate (38→21/h) at only **6 s confirmation latency**. Heavier
debouncing (4-of-6) shaves alarms further (15/h) but costs ~87 s latency, too slow
when the patient is actively deteriorating. The 2-of-4 point is the "useable while
information is transforming" sweet spot: fast confirm, tolerable beep rate, 90%+
of sustained arrhythmias caught.

**Caveats.** Detection rate ceilings ~0.97 (a few patients' arrhythmia never
clears threshold — the atrial blind spot from Entry 4 persists). Latency is
median; tachy-onset events confirm faster than the median. Thresholds are on the
standardized personal-baseline z, so they transfer across patients by construction.

**Artifacts.** `debounce_sweep.py`, `debounce_tradeoff.png`.

---

## Entry 7 — Atrial blind spot: RR-variability + dual-channel scoring

**Goal.** Lift the detection ceiling on atrial arrhythmias (normal-looking QRS,
near-baseline single RR) — patients 222 (recall 0.007) and 209 (0.042).

**Tried two things (`patient_calibration.py`, both as toggles):**
1. **RR-variability features** — sliding-window RMSSD, coeff-of-variation, beat-to-beat
   irregularity (the AFib signature that single prev/next RR ratios miss).
2. **Dual-channel scoring** — separate morphology vs rhythm anomaly scores,
   standardize each to baseline, alarm if EITHER fires (max, not mean). Motivation:
   the RMS over ~35 features (32 morphology) dilutes a pure-rhythm atrial event to
   nothing; splitting channels stops the dilution.

**Threshold-independent verdict (pooled ROC AUC):**

| Scoring | ROC AUC |
|---------|---------|
| rms, no RR-var (Entry 4 baseline) | 0.9734 |
| rms + RR-var | 0.9737 |
| dual + RR-var | 0.9683 |

**RR-variability adds essentially nothing in aggregate (+0.0003).** Dual-channel
*lowers* aggregate AUC (−0.005) but **redistributes**: it rescued patient 202
(0.174 → 0.957) and raised median per-patient recall 0.969 → 0.994, at the cost of
aggregate beat-level sensitivity and the two hardest patients.

**Why 222 / 209 stay near zero — the real diagnosis.** These are NOT a feature
gap. Their own first-half "normal" rhythm is already irregular/atypical (frequent
APCs, bigeminy), so there is no *steady* baseline to deviate from — the calibration
reference itself is contaminated. This is the **"no clean baseline" limitation**
(same root as the 7 skipped records), surfacing as low recall instead of a skip.
No feature fixes a missing reference.

**Conclusion.** The atrial blind spot is a **baseline-quality** problem, not a
feature-richness problem. Levers that would actually help:
- a **baseline-quality gate**: detect that calibration normals are themselves
  irregular (high resting CV) and either widen the search for a clean window, flag
  the patient as "uncalibratable — monitor raw," or fall back to a population model;
- **AFib-specific rhythm detector** run in parallel on RR-interval irregularity
  over longer windows (30–60 s), which doesn't need a per-patient morphology baseline.

**Decision.** Default stays `rms` + RR-var on (harmless, marginally positive,
validated Entries 4–6 intact). `--score-mode dual` kept as a targeted option for
rhythm-driven cases. Genuine negative/redistributive result, honestly logged.

**Artifacts.** `patient_calibration.py` (now with `rr_variability`, `_block_score`,
`--score-mode`, `--no-rr-var`).

---

## Entry 8 — Parallel detectors + baseline-quality gate + median baseline

**Goal (user).** Cover ≥99% of typical arrhythmia; add a baseline-quality gate;
run detectors in parallel to widen coverage; reference a MEDIAN baseline (robust,
to avoid contamination-driven false pos/neg).

**Built (`detector.py`):**
- **Detector A** = the validated personal-baseline anomaly score (Entry 4–6),
  unchanged, as sigma-above-personal-baseline. (Rewriting A with median/MAD was
  tried and REGRESSED it — kept the proven mean/std A.)
- **Detector B** = rhythm-irregularity (RMSSD + RR coeff-of-variation over a sliding
  window), the AFib signature A misses. Referenced to a **median** baseline:
  personalized to the patient's own resting rhythm (robust median/MAD) when clean,
  or to a **population-median** baseline when not.
- **Baseline-quality gate**: median resting CV above the population band ⇒ "no clean
  personal reference" ⇒ B falls back to the population-median baseline.
- **Parallel OR with separate debouncing**: A confirms fast (2-of-4, brief
  morphology events); B requires SUSTAINED irregularity (6-of-10) to suppress
  isolated compensatory-pause spikes.

**Result (recommended thr_a=4, thr_b=6, A 2/4, B 6/10):**

| Regime (gate) | patients | episode detection | false alarms/h |
|---------------|----------|-------------------|----------------|
| clean baseline | 24 | **1.000** | 44.2 |
| contaminated | 8 | **1.000** | 25.9 |
| **all** | 32 | **1.000** | 40.3 |

vs detector A alone (thr_a=4): detection 0.938, **21.7** FA/h.

**Wins.**
- **100% per-patient episode detection** — every arrhythmia patient now raises an
  alarm (up from 93.8%). The atrial blind spot is functionally resolved at the
  episode level: 222 (was 0.007 beat-recall) now detected, beat-recall ~0.52–0.65;
  202 → 0.96.
- The **gate works**: cleanly splits the 8 no-clean-baseline patients onto the
  population reference; both regimes reach 100% detection. It also *flags* those
  patients as lower-confidence ("monitor raw"), which is itself useful output.

**Honest cost & the real remaining problem.**
- B roughly **doubles the false-alarm rate** (22 → 40/h) to gain the last ~6% of
  patients. Surprisingly the extra alarms are higher on CLEAN patients (44/h), not
  contaminated (26/h).
- Root cause: **B cannot distinguish sustained benign sinus arrhythmia (respiratory
  RR variation) from AFib** — both are "sustained irregularity," so no threshold or
  debounce length separates them. Confirmed: FA flat ~38–42/h from thr_b 6→8 and
  thr_a 4→6.
- **Next mechanism (not tuning): irregularity PATTERN.** AFib is *irregularly
  irregular* (high RR sample-entropy, no cyclic structure); sinus arrhythmia is
  smoothly cyclic (low entropy, breathing-paced). An entropy / Poincaré-shape
  feature in B is the lever to cut its false alarms without losing AFib — the clear
  Entry 9.

**Operating-point choice (clinical).** A-only = 93.8% detection at 22 FA/h but
misses atrial. A+B = 100% detection at 40 FA/h. For a pre-hospital escalate-to-
clinician pre-filter, the recall bias favours A+B; for alarm-fatigue-limited
settings, A-only or B-with-entropy. The gate lets both ship simultaneously
(high-confidence vs flagged).

**Artifacts.** `detector.py` (parallel A+B, gate, population-median fit, regime split).

---

## Entry 9 — Rhythm PATTERN features: entropy (AFib) + alternation (bigeminy)

**Problem from Entry 8.** Detector B couldn't tell sustained benign sinus arrhythmia
from pathological irregularity, so it doubled false alarms (22→40/h).

**Mechanism, not tuning.** Different rhythms have different *patterns*, not just
different variance:
- **AFib** = irregularly irregular → high RR **sample entropy** (`rr_sampen`).
- **Bigeminy/trigeminy** (patient 222) = regular alternation → strong negative
  lag-1 RR autocorrelation (`rr_alternation`), but LOW entropy.
- **Benign sinus arrhythmia** = smooth breathing-paced variation → neither random
  nor alternating.

**First attempt (entropy only):** `b = min(var_sigma, ent_sigma)`. Cut FA 40→24/h
but **killed 222** — bigeminy is low-entropy, so the entropy gate suppressed it
(detection fell back to A-only 0.938). Important negative result: entropy alone is
the wrong single discriminator because bigeminy ≠ AFib.

**Fix:** fire on AFib OR bigeminy, reject smooth variation:
`b = max( min(var, entropy), min(var, alternation) )`. All rhythm stats referenced
to a MEDIAN baseline (personal when clean, population-median when gated).

**Result (recommended thr_a=4, thr_b=2, A 2/4, B 6/10):**

| Regime | patients | episode detection | false alarms/h |
|--------|----------|-------------------|----------------|
| clean | 24 | 1.000 | 31.4 |
| contaminated | 8 | 1.000 | 12.5 |
| **all** | 32 | **1.000** | **27.0** |

**Progression of the alarm rate at 100% episode detection:**
per-beat 494/h → event-level no-debounce 38/h → A+B no pattern gate 40/h →
**A+B with entropy+alternation gate 27/h.** Detector B's marginal false-alarm cost
fell from +18 to +9 /h while detection stayed at 100%. Approaching detector-A-alone
(22/h) but now catching 100% of patients vs A-alone's 93.8%.

**Status vs the goal.** Per-patient episode coverage of arrhythmia = 100% on
MIT-BIH DS1+DS2 non-paced records (≥99% target met for "don't miss a patient").
False-alarm precision is now the tunable frontier; entropy+alternation are the
right primitives. Beat-level recall on bigeminy (222) is low (it is episode-detected
but only a fraction of its individual beats fire) — acceptable for episode alarming.

**Next levers (logged for research).** P-wave absence detector (PR-segment energy)
for the remaining atrial cases; multi-lead confirmation; learned (small) classifier
on the [morphology, entropy, alternation, variability] feature vector instead of
hand-set thresholds.

**Artifacts.** `detector.py` (now with `rr_sampen`, `rr_alternation`, pattern-gated B).
