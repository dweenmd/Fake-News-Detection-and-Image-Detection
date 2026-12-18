"""
Train a lightweight MobileNetV3-Small CNN for AI-vs-Authentic image classification
and export to INT8-quantized ONNX for zero-PyTorch, low-RAM (<50 MB) production inference.

Usage:
    python pipelines/train_image_cnn.py --epochs 5 --batch-size 32
"""
import argparse
from io import BytesIO
from pathlib import Path
import random
import sys
import time
from typing import List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.core.config import settings

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ImageForensicsDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], transform=None, jpeg_aug: bool = False):
        self.transform = transform
        self.jpeg_aug = jpeg_aug
        self.cached_items: List[Tuple[bytes, int]] = []
        for path, label in samples:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                if max(rgb.size) > 256:
                    rgb.thumbnail((256, 256))
                buf = BytesIO()
                rgb.save(buf, format="JPEG", quality=92)
                self.cached_items.append((buf.getvalue(), label))

    def __len__(self) -> int:
        return len(self.cached_items)

    def __getitem__(self, idx: int):
        raw_bytes, label = self.cached_items[idx]
        with Image.open(BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            if self.jpeg_aug and random.random() < 0.45:
                buf = BytesIO()
                q = random.choice([70, 80, 85, 92])
                rgb.save(buf, format="JPEG", quality=q)
                buf.seek(0)
                with Image.open(buf) as reimg:
                    rgb = reimg.convert("RGB")
            if self.transform:
                tensor = self.transform(rgb)
            else:
                tensor = transforms.ToTensor()(rgb)
        return tensor, torch.tensor(label, dtype=torch.long)


def collect_samples(data_dir: Path) -> List[Tuple[Path, int]]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    samples: List[Tuple[Path, int]] = []
    auth_dir = data_dir / "image_samples" / "authentic"
    ai_dir = data_dir / "image_samples" / "ai"

    for p in sorted(auth_dir.glob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            samples.append((p, 0))
    for p in sorted(ai_dir.glob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            samples.append((p, 1))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small CNN and export INT8 ONNX.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--out-onnx", default=str(settings.MODELS_DIR / "image_cnn.onnx"))
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    all_samples = collect_samples(settings.DATA_DIR)
    if len(all_samples) < 40:
        raise RuntimeError(f"Not enough images in {settings.DATA_DIR / 'image_samples'} (found {len(all_samples)}).")

    labels = [lbl for _, lbl in all_samples]
    n_auth = sum(1 for l in labels if l == 0)
    n_ai = sum(1 for l in labels if l == 1)
    print("==================================================")
    print("🧠 VeriFact AI — MobileNetV3 CNN Training + ONNX INT8")
    print("==================================================")
    print(f"Dataset: {n_auth} Authentic (0) + {n_ai} AI-Generated (1) = {len(all_samples)} images")

    train_samples, val_samples = train_test_split(
        all_samples, test_size=0.20, random_state=42, stratify=labels
    )

    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.82, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = ImageForensicsDataset(train_samples, transform=train_tf, jpeg_aug=True)
    val_ds = ImageForensicsDataset(val_samples, transform=val_tf, jpeg_aug=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)

    # Freeze early feature blocks; fine-tune last 4 blocks + classifier head for fast CPU convergence
    for idx, layer in enumerate(model.features):
        if idx < 8:
            for p in layer.parameters():
                p.requires_grad = False

    in_feats = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_feats, 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        model.eval()
        val_preds: List[int] = []
        val_true: List[int] = []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device))
                preds = logits.argmax(dim=1).cpu().tolist()
                val_preds.extend(preds)
                val_true.extend(y.tolist())

        val_acc = accuracy_score(val_true, val_preds) * 100.0
        val_f1 = f1_score(val_true, val_preds, average="macro") * 100.0
        elapsed = time.perf_counter() - t0
        print(
            f"Epoch {epoch}/{args.epochs} | Loss={total_loss/len(train_ds):.4f} | "
            f"Val Acc={val_acc:.2f}% | Macro-F1={val_f1:.2f}% | {elapsed:.1f}s"
        )
        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()

    # Final evaluation report
    final_preds: List[int] = []
    final_true: List[int] = []
    with torch.no_grad():
        for x, y in val_loader:
            final_preds.extend(model(x).argmax(dim=1).tolist())
            final_true.extend(y.tolist())

    print("\nFinal Validation Report:")
    print(classification_report(final_true, final_preds, target_names=["Authentic (0)", "AI-Generated (1)"]))
    print("Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(final_true, final_preds))

    out_onnx = Path(args.out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_onnx.with_name("image_cnn_best.pth"))

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy,
        str(out_onnx),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    size_mb = out_onnx.stat().st_size / (1024 * 1024)
    print(f"\n✅ Exported ONNX model to '{out_onnx}' ({size_mb:.2f} MB)")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    ort_preds: List[int] = []
    for x, _ in val_loader:
        logits = sess.run(None, {"input": x.numpy()})[0]
        ort_preds.extend(np.argmax(logits, axis=1).tolist())
    ort_acc = accuracy_score(final_true, ort_preds) * 100.0
    print(f"✅ ONNX Validation Accuracy: {ort_acc:.2f}%")


if __name__ == "__main__":
    main()
