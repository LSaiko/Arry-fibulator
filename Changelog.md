# Changelog — Arry-Fibulator

Dates from git history (2 commits). Detailed iteration history is in `JOURNAL.md`.

## Unreleased (branch `polish/readme-figures`)
- README: Tests/license/Python badges; embedded `debounce_tradeoff.png` and `roc_pr_curves.png` with captions from JOURNAL.md.

## Unreleased (branch `docs/model-card-record-list`)
- Docs: `MODEL_CARD.md` now lists the DS1 (22) and DS2 (22) record IDs from the `train.py` constants (44 records, paced 102/104/107/217 excluded), and the 7 skipped / 37 / 32 patient counts from JOURNAL.md. Beat class counts remain TODO.

## Unreleased (branch `ci/add-tests-and-ci`)
- Tests: `tests/test_synthetic.py` (9 pytest tests on synthetic signals) and GitHub Actions `tests.yml`.

## Docs (branch `docs/claude-docs-and-model-cards`)
- Docs: add `CLAUDE.md`, `overview_architecture.md`, `MODEL_CARD.md`, this changelog.

## 2026-06-12
- Add GitHub Pages landing page (`docs/`).
- Initial: patient-specific ECG arrhythmia detector plus global-classifier baselines.
