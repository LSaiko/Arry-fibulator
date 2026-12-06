# Architecture overview — Arry-Fibulator

## Purpose
Alert when a patient leaves their own steady cardiac rhythm (PVC runs, atrial ectopy, bigeminy, AFib), fast enough to help during ambulance transport and tolerant of noisy legacy equipment. Research prototype; not a medical device.

## Data flow
```
MIT-BIH Arrhythmia DB (WFDB)
  ├─ ecg_dataset.py / prepare_data.py -> 10 s spectrogram PNGs -> train.py (ResNet-18 global baseline)
  ├─ beat_dataset.py -> single-beat waveform + RR features -> train_1d.py (1-D CNN, 2-lead)
  └─ detector.py (deployable, no training, no GPU)
        per beat:
          Detector A: morphology + RR anomaly vs the patient's own baseline
          Detector B: rhythm irregularity (RR sample entropy for AFib, alternation for bigeminy) vs MEDIAN baseline
        baseline-quality GATE: contaminated baseline -> population-median fallback + flag
        k-of-m DEBOUNCE: A 2-of-4, B 6-of-10
        -> episode alarm -> escalate to clinician
```

## Components
| Path | Role |
|---|---|
| `patient_calibration.py` | per-patient calibrate-then-detect scorer |
| `roc_threshold_sweep.py`, `debounce_sweep.py` | operating points, calibration-size sweep, alarm-rate vs detection |
| `detector.py` | final parallel detector |
| `train.py`, `train_1d.py` | global-classifier baselines |
| `docs/` | landing page, ROC/PR and debounce trade-off figures |
| `JOURNAL.md` | 9 entries: baseline, 1-D CNN, 2-lead, patient calibration, ROC sweep, debouncing, atrial blind spot, parallel detectors, rhythm pattern features |

## Local artefacts
`beatcnn_2lead.pt`, `beatcnn_ecg.pt`, `resnet18_ecg.pt` (baseline weights), `train_full.log`, `roc_pr_curves.png`, `debounce_tradeoff.png`.

## Risks (ISO 14971-style, informal)
| Hazard | Cause | Control | Residual |
|---|---|---|---|
| Missed arrhythmia | Bigeminy beat recall modest, atrial normal-morphology cases hardest | Episode-level detection, sensitivity bias | Open |
| Alarm fatigue | About 27 false alarms/hour | Debouncing (494 to 38 to 27 per hour) | Open |
| No clean baseline | Contaminated calibration window | Gate + population fallback + flag | Mitigated |
| Dataset age/size | One historical database | Stated limitation | Open |

## Verification (IEC 62304 language)
Evidence is journal-documented experiments plus `tests/test_synthetic.py` (9 synthetic-signal tests: DS1/DS2 disjointness, debounce, runs, robust scaling, entropy, alternation, RR variability, spectrogram, sampler) and CI. Tests cover code paths, not detection accuracy.
