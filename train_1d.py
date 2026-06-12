"""
1-D CNN on single-beat raw waveforms + RR-interval features.

Same evaluation protocol as train.py (inter-patient DS1/DS2, weighted sampler,
weighted CE, per-class precision/recall/F1, save-before-eval, CPU eval) so the
numbers are directly comparable to the spectrogram/ResNet-18 baseline.
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from beat_dataset import BeatWaveformDataset
from torch.utils.data import DataLoader, WeightedRandomSampler

from train import DS1, DS2, _resolve, make_balanced_sampler, report_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
class BeatCNN(nn.Module):
    """Compact 1-D CNN; RR features concatenated at the classifier head."""

    def __init__(self, num_classes: int, in_channels: int = 1, n_rr: int = 2):
        super().__init__()

        def block(cin, cout, k=7, p=3):
            return nn.Sequential(
                nn.Conv1d(cin, cout, k, padding=p), nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True), nn.MaxPool1d(2),
            )

        self.features = nn.Sequential(
            block(in_channels, 32), block(32, 64), block(64, 128), block(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(128 + n_rr, 64), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, wave, rr):
        x = self.features(wave)
        x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, rr], dim=1))


# ----------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion) -> float:
    model.train()
    total = 0.0
    for (wave, rr), y in loader:
        wave, rr, y = wave.to(DEVICE), rr.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(wave, rr), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * wave.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval().to(device)
    preds, targets = [], []
    for (wave, rr), y in loader:
        logits = model(wave.to(device), rr.to(device))
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-records", nargs="+", default=DS1)
    ap.add_argument("--test-records", nargs="+", default=DS2)
    ap.add_argument("--db-dir", default="mit-bih")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--channels", type=int, nargs="+", default=[0, 1],
                    help="Signal channels to stack (MIT-BIH: 0=MLII, 1=V1 on most records)")
    ap.add_argument("--class-weight", action="store_true",
                    help="Also weight the CE loss. Off by default: the weighted "
                         "sampler already rebalances, and doing both over-pushes "
                         "minority recall at the cost of precision.")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_records = _resolve(args.train_records, args.db_dir)
    test_records = _resolve(args.test_records, args.db_dir)
    overlap = {r.split("/")[-1].split("\\")[-1] for r in train_records} & \
        {r.split("/")[-1].split("\\")[-1] for r in test_records}
    if overlap:
        raise SystemExit(f"Patient leakage: {sorted(overlap)}")

    train_ds = BeatWaveformDataset(train_records, channels=args.channels)
    val_ds = BeatWaveformDataset(test_records, channels=args.channels)
    train_labels = train_ds.labels
    num_classes = train_ds.num_classes
    class_names = train_ds.class_names()
    print(f"Train: {len(train_ds)} beats | class counts: {Counter(train_labels.tolist())}")
    print(f"Test:  {len(val_ds)} beats | class counts: {Counter(val_ds.labels.tolist())}")

    sampler = make_balanced_sampler(train_labels)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = BeatCNN(num_classes, in_channels=len(args.channels)).to(DEVICE)
    if args.class_weight:
        counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
        ce_weight = torch.tensor(counts.sum() / (counts + 1e-8), dtype=torch.float32)
        ce_weight = (ce_weight / ce_weight.mean()).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=ce_weight)
    else:
        criterion = nn.CrossEntropyLoss()  # sampler alone handles imbalance
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion)
        print(f"epoch {epoch:2d}/{args.epochs}  train_loss={loss:.4f}", flush=True)

    torch.save(model.state_dict(), "beatcnn_2lead.pt")
    print("\nSaved model -> beatcnn_2lead.pt", flush=True)

    y_true, y_pred = evaluate(model, val_loader, device="cpu")
    report_metrics(y_true, y_pred, class_names)


if __name__ == "__main__":
    main()
