# Model Card — Arry-Fibulator

> Research prototype. **Not a medical device**; no clinical certification.

## Components
| Component | Type | Trained here? |
|---|---|---|
| Per-patient detector (A: morphology+RR, B: rhythm irregularity) | Calibrate-then-detect anomaly scoring | No global training; calibrates on each patient's baseline |
| ResNet-18 on spectrograms | Global beat/segment classifier baseline | Yes (`resnet18_ecg.pt`) |
| 1-D CNN + RR; 2-lead CNN | Global baselines | Yes (`beatcnn_ecg.pt`, `beatcnn_2lead.pt`) |

## Data
MIT-BIH Arrhythmia Database (PhysioNet; Moody and Mark), inter-patient split DS1 to DS2. Not redistributed. Class counts and exact record lists: **TODO** (see JOURNAL.md).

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
Single 1970s–80s database; modest bigeminy beat recall; pure atrial cases with normal morphology hardest; needs a clean baseline window per patient (otherwise population fallback, flagged); about 27 false alarms/hour is still high for practical use; per-patient 100% detection is on a small cohort (patient count: **TODO**).

## Risks and controls (ISO 14971-style)
See `overview_architecture.md` risk table (missed arrhythmia, alarm fatigue, contaminated baseline, dataset age).

## Verification (IEC 62304 language)
JOURNAL.md experiments, ROC/PR and debounce figures, `train_full.log`. Code-path tests and CI exist (`tests/`); they do not measure detection performance.
