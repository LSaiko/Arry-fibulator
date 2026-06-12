"""
Fine-tune a pretrained ResNet-18 on ECG spectrograms for beat classification.

- Freezes all layers EXCEPT layer3, layer4, and the classifier head.
- Trains for 20 epochs.
- Uses a WeightedRandomSampler to counter the heavy normal-beat majority.
- Reports per-class precision / recall / F1 — framed as the FDA-relevant
  evaluation (see report_metrics docstring).

Usage:
    python train.py --records mit-bih/100 mit-bih/101 mit-bih/200 ...
"""

from __future__ import annotations

import argparse
import os
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.datasets import ImageFolder

from ecg_dataset import ECGSpectrogramDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
# Model: ResNet-18, 1-channel input, last two blocks + head trainable
# ----------------------------------------------------------------------------
def build_model(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Adapt the stem to single-channel spectrograms by averaging the pretrained
    # RGB conv weights into one input channel (keeps useful low-level filters).
    old = model.conv1
    new_conv = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                         stride=old.stride, padding=old.padding, bias=False)
    with torch.no_grad():
        new_conv.weight.copy_(old.weight.mean(dim=1, keepdim=True))
    model.conv1 = new_conv

    # Freeze everything first...
    for p in model.parameters():
        p.requires_grad = False
    # ...then unfreeze the last two residual blocks + the new head.
    for name, module in model.named_children():
        if name in ("layer3", "layer4"):
            for p in module.parameters():
                p.requires_grad = True
    # conv1 was just replaced -> its params are trainable (we want them tuned).
    for p in model.conv1.parameters():
        p.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, num_classes)  # trainable head
    return model.to(DEVICE)


# ----------------------------------------------------------------------------
# Weighted sampling for class imbalance
# ----------------------------------------------------------------------------
def make_balanced_sampler(labels: np.ndarray) -> WeightedRandomSampler:
    counts = Counter(labels.tolist())
    # inverse-frequency weight per class, then per-sample weight
    class_weight = {c: 1.0 / n for c, n in counts.items()}
    sample_weights = np.array([class_weight[int(l)] for l in labels], dtype=np.float64)
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


# ----------------------------------------------------------------------------
# Train / eval loops
# ----------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion) -> float:
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device=DEVICE):
    model.eval().to(device)
    preds, targets = [], []
    for x, y in loader:
        logits = model(x.to(device))
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(preds)


def report_metrics(y_true, y_pred, class_names) -> None:
    """
    Per-class precision / recall / F1.

    FDA framing: for an arrhythmia detector, the clinically meaningful quantities
    are reported PER CLASS, not as a single accuracy number. Aggregate accuracy
    is dominated by the normal-beat majority and hides poor minority performance.
      - Recall (sensitivity) per arrhythmia class = fraction of true events caught;
        the primary safety metric (missed ventricular beats are the dangerous error).
      - Precision (PPV) per class = trustworthiness of a positive flag; drives the
        false-alarm burden on clinicians.
      - F1 balances the two for ranking model versions.
    We report all three per class plus the confusion matrix so reviewers can read
    the exact error directions.
    """
    print("\n=== Per-class metrics (FDA-relevant framing) ===")
    labels = list(range(len(class_names)))  # report every class, even absent ones
    print(classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        digits=4, zero_division=0,
    ))
    print("Confusion matrix (rows = true, cols = predicted):")
    print("labels:", class_names)
    print(confusion_matrix(y_true, y_pred, labels=labels))


# ----------------------------------------------------------------------------
# Standard MIT-BIH inter-patient split (de Chazal et al. 2004): no patient
# appears in both sets, so reported metrics reflect generalization to unseen
# patients rather than memorized per-patient morphology. The 4 paced records
# (102, 104, 107, 217) are conventionally excluded from beat classification.
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]


def _resolve(records, db_dir):
    """Accept either bare record ids ('100') or full paths ('mit-bih/100')."""
    out = []
    for r in records:
        out.append(r if ("/" in r or "\\" in r) else f"{db_dir}/{r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-records", nargs="+", default=DS1,
                    help="WFDB record ids/paths for training (default: MIT-BIH DS1)")
    ap.add_argument("--test-records", nargs="+", default=DS2,
                    help="WFDB record ids/paths for evaluation (default: MIT-BIH DS2)")
    ap.add_argument("--db-dir", default="mit-bih",
                    help="Directory holding records when bare ids are given")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--png-root", default=None,
                    help="If set, train from precomputed PNGs in "
                         "<png-root>/train and <png-root>/test (see prepare_data.py) "
                         "instead of recomputing spectrograms from WFDB every epoch.")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader workers. Use >0 only with --png-root (the raw "
                         "WFDB path caches signals in-process and is not worker-safe).")
    ap.add_argument("--disable-cudnn", action="store_true",
                    help="Disable cuDNN and use PyTorch's precompiled native conv "
                         "kernels. Needed on Blackwell (sm_120) GPUs where cuDNN's "
                         "runtime ptxas JIT fails under host-RAM pressure.")
    args = ap.parse_args()

    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
        print("cuDNN disabled -> using native conv kernels (no runtime JIT).")

    train_records = _resolve(args.train_records, args.db_dir)
    test_records = _resolve(args.test_records, args.db_dir)
    overlap = set(map(os.path.basename, train_records)) & \
        set(map(os.path.basename, test_records))
    if overlap:
        raise SystemExit(f"Patient leakage: records in both train and test: {sorted(overlap)}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ImageNet normalization, broadcast to the single channel we use.
    tfm = transforms.Compose([
        transforms.ToTensor(),  # (1,H,W) in [0,1]
        transforms.Normalize(mean=[0.449], std=[0.226]),
    ])

    # Two independent datasets over disjoint patients — no random_split.
    if args.png_root:
        # Fast path: read precomputed grayscale PNGs. Both train/ and test/
        # contain the same sorted class folders, so class_to_idx matches.
        gray = lambda p: Image.open(p).convert("L")
        train_ds = ImageFolder(os.path.join(args.png_root, "train"),
                               transform=tfm, loader=gray)
        val_ds = ImageFolder(os.path.join(args.png_root, "test"),
                             transform=tfm, loader=gray)
        if train_ds.class_to_idx != val_ds.class_to_idx:
            raise SystemExit("train/test class_to_idx mismatch — re-run prepare_data.py")
        train_labels = np.array(train_ds.targets, dtype=np.int64)
        class_names = train_ds.classes
        num_classes = len(class_names)
        val_targets = lambda: np.array(val_ds.targets)
    else:
        train_ds = ECGSpectrogramDataset(train_records, transform=tfm)
        val_ds = ECGSpectrogramDataset(test_records, transform=tfm)
        train_labels = train_ds.labels
        class_names = train_ds.class_names()
        num_classes = train_ds.num_classes

    print(f"Train: {len(train_ds)} windows | class counts: "
          f"{Counter(train_labels.tolist())}")

    sampler = make_balanced_sampler(train_labels)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              sampler=sampler, num_workers=args.num_workers,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers,
                            persistent_workers=args.num_workers > 0)

    model = build_model(num_classes)
    # Weighted CE on top of the sampler hardens minority-class learning further.
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    ce_weight = torch.tensor(counts.sum() / (counts + 1e-8), dtype=torch.float32)
    ce_weight = (ce_weight / ce_weight.mean()).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=ce_weight)

    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr,
    )

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion)
        print(f"epoch {epoch:2d}/{args.epochs}  train_loss={loss:.4f}")

    # Save BEFORE evaluation so a crash in eval never discards trained weights.
    torch.save(model.state_dict(), "resnet18_ecg.pt")
    print("\nSaved model -> resnet18_ecg.pt")

    # Evaluate on CPU: forward-only, cheap, and avoids the intermittent WDDM
    # host-memory CUDA faults that hit the large eval pass on this box.
    y_true, y_pred = evaluate(model, val_loader, device="cpu")
    report_metrics(y_true, y_pred, class_names)


if __name__ == "__main__":
    main()
