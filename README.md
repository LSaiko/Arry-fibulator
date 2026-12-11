# Arry-Fibulator

[![Tests](https://github.com/LSaiko/Arry-Fibulator/actions/workflows/tests.yml/badge.svg)](https://github.com/LSaiko/Arry-Fibulator/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)

**Patient-specific ECG arrhythmia detection for pre-hospital (ambulatory) monitoring.**

Live demo / test site: **[lsaiko.github.io/Arry-Fibulator](https://lsaiko.github.io/Arry-Fibulator)**

---

## Purpose

Detect when a patient is leaving their own steady cardiac rhythm and entering
arrhythmia (PVC runs, atrial ectopy, bigeminy, AFib) — fast enough to be useful
**while an ambulance is en route to a medical facility**, and on the noisy, legacy
equipment ambulatory services actually run.

The headline finding of this project is a **reframing**: a global "classify this
beat" model fails to generalize across patients, but a **per-patient anomaly
detector** — learn one patient's steady baseline, alarm on departure — works, and
mirrors how a real wearable/Holter filter deploys.

## Key results (MIT-BIH Arrhythmia DB, inter-patient DS1→DS2)

| Approach | Macro F1 / Detection | Notes |
|----------|----------------------|-------|
| Spectrogram + ResNet-18 (global classifier) | macro F1 **0.357** | hits an inter-patient ceiling |
| 1-D CNN + RR (global) | macro F1 0.343 | architecture changes don't move it |
| 2-lead CNN (global) | macro F1 0.297 | naive 2nd lead hurts (heterogeneous leads) |
| **Patient-specific anomaly detection** | macro F1 **0.879** | each patient is their own control |
| **+ episode debouncing + parallel rhythm detector** | **100% per-patient episode detection** @ ~27 false-alarms/h | deployable pre-filter |

The progression from a leaky 1.0000 (within-patient) down to an honest 0.357
(inter-patient global) and back up to **100% per-patient episode detection** is the
story of the project — documented step by step, including the negative results, in
**[JOURNAL.md](JOURNAL.md)**.

### Figures

![Debouncing: episode detection vs alarm rate](debounce_tradeoff.png)
*Per-patient arrhythmia detection rate (y) against false-alarm events per hour (x), one curve per k-of-m debounce setting (1-of-1, 2-of-4, 3-of-5, 4-of-6, 5-of-8). From `debounce_sweep.py`; see JOURNAL.md Entry 6, where at matched 90.6% patient detection 2-of-4 cuts false alarms from 38.3/h (no debounce) to 20.6/h at 6.1 s latency.*

![ROC and PR curves](roc_pr_curves.png)
*ROC / precision-recall curves from `roc_threshold_sweep.py` (JOURNAL.md Entry 5). Per-beat alarming at the high-sensitivity point produced about 494 false alarms/hour, which motivated the debouncing above.*

### Detector design (final)

```
per-beat  ──►  Detector A: morphology + RR anomaly vs the patient's own baseline
          └─►  Detector B: rhythm irregularity — fires on AFib (high RR sample
                            entropy) OR bigeminy (RR alternation), vs a MEDIAN
                            baseline (personal when clean, population when not)
   │
   ├─ baseline-quality GATE: contaminated baseline ⇒ population-median fallback + flag
   └─ k-of-m DEBOUNCE: A confirms fast (2-of-4), B requires sustained irregularity (6-of-10)
          │
          ▼
     episode alarm  →  escalate to clinician
```

Why each piece exists (and the false-alarm reduction it bought: 494 → 38 → 27 /hour)
is in the journal.

## Repository layout

| File | Role |
|------|------|
| `ecg_dataset.py` | WFDB → 10s spectrogram-image `Dataset` + PNG export |
| `prepare_data.py` | Precompute the spectrogram PNGs once |
| `train.py` | Fine-tune ResNet-18 (global baseline); per-class FDA-style metrics |
| `beat_dataset.py` | WFDB → single-beat raw waveform + RR features `Dataset` |
| `train_1d.py` | 1-D CNN / 2-lead global classifier |
| `patient_calibration.py` | **Per-patient calibrate-then-detect** anomaly scorer |
| `roc_threshold_sweep.py` | ROC/PR, operating points, calibration-size sweep |
| `debounce_sweep.py` | k-of-m episode debouncing analysis |
| `detector.py` | **Final parallel detector** (A + B, gate, pattern features) |
| `JOURNAL.md` | Full engineering log — every iteration and negative result |

## Usage

```bash
pip install -r requirements.txt

# 1. Get the data (PhysioNet, ~90 MB)
python -c "import wfdb; wfdb.dl_database('mitdb','mit-bih')"

# 2. Run the deployable detector (per-patient, no training, no GPU)
python detector.py --thr-a 4 --thr-b 2          # 100% episode detection, ~27 FA/h

# 3. (optional) reproduce the global-classifier baseline
python prepare_data.py                           # precompute spectrogram PNGs
python train.py --png-root spectrograms --disable-cudnn --batch-size 32

# 4. (optional) analysis
python patient_calibration.py                    # per-patient metrics
python roc_threshold_sweep.py                    # ROC + operating points
python debounce_sweep.py                         # alarm-rate vs detection
```

> **Note (Blackwell GPUs):** on an RTX 50-series (sm_120) under Windows/WDDM,
> cuDNN's runtime JIT can crash training under host-memory pressure. Use
> `--disable-cudnn` and batch ≤ 32, or train on CPU. The detector itself needs no GPU.

## Usability & scope

- **Intended use:** an onset-alerting **pre-filter** that escalates to a clinician —
  biased toward sensitivity (catch every patient) with debouncing to keep the
  beep rate workable for paramedics. Not a diagnostic device.
- **Calibration:** needs a short window of the patient's confirmed-normal rhythm.
  Patients with no clean baseline are detected via a population fallback **and
  flagged** as lower-confidence ("monitor raw").
- **Known limits:** beat-level recall on bigeminy is modest (episode-detected, not
  every beat); pure atrial cases with normal morphology remain the hardest; results
  are on a single historical database (1970s-80s recordings) and not yet validated
  on modern multi-lead ambulatory data.

## Data & attribution

Uses the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/) (Moody
& Mark, PhysioNet). Data is **not** redistributed here — download it with the
command above. This is a research prototype, **not a medical device**, and carries
no clinical certification.
