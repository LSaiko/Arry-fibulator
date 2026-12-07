# Model Card — Arry-Fibulator

> Research prototype. **Not a medical device**; no clinical certification.

## Components
| Component | Type | Trained here? |
|---|---|---|
| Per-patient detector (A: morphology+RR, B: rhythm irregularity) | Calibrate-then-detect anomaly scoring | No global training; calibrates on each patient's baseline |
| ResNet-18 on spectrograms | Global beat/segment classifier baseline | Yes (`resnet18_ecg.pt`) |
| 1-D CNN + RR; 2-lead CNN | Global baselines | Yes (`beatcnn_ecg.pt`, `beatcnn_2lead.pt`) |

## Data
MIT-BIH Arrhythmia Database (PhysioNet; Moody and Mark), inter-patient split DS1 to DS2 (de Chazal et al. 2004, as stated in `train.py`). Not redistributed; `mit-bih/` is untracked.

**Record lists** (from the `DS1` and `DS2` constants in `train.py`; the same constants are used by `detector.py`, `patient_calibration.py`, `train_1d.py`, `prepare_data.py`, and the sweep scripts):

| Split | Count | Records |
|---|---|---|
| DS1 (train) | 22 | 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230 |
| DS2 (test) | 22 | 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234 |

- Total: 44 records. DS1 and DS2 do not overlap (checked in `train.py` and `tests/test_synthetic.py`).
- Paced records 102, 104, 107 and 217 are excluded from both lists, as `train.py` specifies. The local `mit-bih/` folder also holds these four, so it contains 48 `.hea` files in total.
- Patient count: 44 patients, one record per patient (the code treats each record as one patient).
- Records skipped for lack of a clean baseline (JOURNAL.md, Entry 4): 109, 118, 207, 111, 214, 232, 124 (7 records). This leaves 37 patients in the ROC analysis (JOURNAL.md, ROC section: 37 patients, 9.3 h monitored).
- Episode-detection table (JOURNAL.md): 32 patients (24 clean baseline, 8 contaminated). The reason 32 differs from 37 is not stated in the repo: **TODO**.
- Beat (class) counts per split and per class: **TODO** (not derived in this card).

## Results (README, inter-patient)
| Approach | Result |
|---|---|
| Spectrogram + ResNet-18 (global) | macro F1 0.357 |
| 1-D CNN + RR (global) | macro F1 0.343 |
| 2-lead CNN (global) | macro F1 0.297 |
| Patient-specific anomaly detection | macro F1 0.879 |
| + debouncing + parallel rhythm detector | 100% per-patient episode detection at about 27 false alarms/hour |

False alarms fell 494 to 38 to 27 per hour across design steps. A within-patient evaluation scored 1.0000 because of leakage; the honest inter-patient number is 0.357.

## Intended use
Onset-alerting pre-filter for pre-hospital monitoring that escalates to a clinician; sensitivity-biased.

## Out of scope
Diagnosis, treatment decisions, unsupervised use, modern multi-lead ambulatory devices without re-validation.

## Limitations
Single 1970s–80s database; modest bigeminy beat recall; pure atrial cases with normal morphology hardest; needs a clean baseline window per patient (otherwise population fallback, flagged); about 27 false alarms/hour is still high for practical use; per-patient 100% detection is on a small cohort (32 patients in the episode-detection table; 44 records in DS1+DS2).

## Risks and controls (ISO 14971-style)
See `overview_architecture.md` risk table (missed arrhythmia, alarm fatigue, contaminated baseline, dataset age).

## Verification (IEC 62304 language)
JOURNAL.md experiments, ROC/PR and debounce figures, `train_full.log`. Code-path tests and CI exist (`tests/`); they do not measure detection performance.
