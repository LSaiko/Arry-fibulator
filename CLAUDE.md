# CLAUDE.md — Arry-Fibulator

Patient-specific ECG arrhythmia onset detection for pre-hospital monitoring, on MIT-BIH (inter-patient DS1 to DS2). Headline: global classifiers plateau (macro F1 0.34–0.36); per-patient anomaly detection reaches macro F1 0.879 and 100% per-patient episode detection at about 27 false alarms/hour. See `README.md`, `JOURNAL.md`, `MODEL_CARD.md`, `overview_architecture.md`.

## Claude role
**Reviewer / maintainer only.** No runtime Claude call. A future Synthesizer could explain an alarm in plain English to a clinician; it would receive only alarm JSON, never the waveform, and never suppress or raise an alarm. Not implemented.
- NEVER: quote a number not in README/JOURNAL/logs. Unknown = `TODO`.
- NEVER: call this a medical device or imply clinical validation (README: research prototype, 1970s–80s data).
- NEVER: redistribute MIT-BIH (PhysioNet); data directories stay untracked.
- Keep negative results and the leakage story (within-patient 1.0000 vs honest 0.357) in `JOURNAL.md`.

## Confidence
The detector uses thresholds (`--thr-a 4 --thr-b 2`) and k-of-m debouncing (A: 2-of-4, B: 6-of-10), not a probability score. Baseline-quality gate flags patients with contaminated baselines as lower-confidence ("monitor raw"). Portfolio bands (HIGH >= 0.80, AMBIGUOUS 0.55–0.79, LOW < 0.55) do not map directly; the gate is the nearest analogue. TODO: define alarm confidence tiers if needed.

## Commands
```
pip install -r requirements.txt
python -c "import wfdb; wfdb.dl_database('mitdb','mit-bih')"
python detector.py --thr-a 4 --thr-b 2
python train.py --png-root spectrograms --disable-cudnn --batch-size 32    # global baseline
```
RTX 50-series on Windows: use `--disable-cudnn` and batch <= 32, or CPU. The detector needs no GPU.

## Regulatory language (IEC 62304 / ISO 14971)
Safety-relevant domain; sensitivity-biased pre-filter that escalates to a clinician. Documents may use hazard and verification vocabulary, no compliance claim. Tests: `pytest -q` (synthetic signals, CPU, no PhysioNet data); CI: `.github/workflows/tests.yml`.

## Palette
`#22d3ee`, `#f97316`, `#94a3b8`.
