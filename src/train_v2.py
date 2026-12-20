import os
import time
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    from src.model import GuitarCRNNv2
except ImportError:
    from model import GuitarCRNNv2

DATA_DIR = "data/processed_v2"
MODEL_OUT = "models/best_crnn_v2.pth"
BATCH_SIZE = 16       # GT 1030 (2 GB VRAM) veya CPU için güvenli boyut
SEQ_LEN = 128         # ~2.97 saniye
EPOCHS = 35
LEARNING_RATE = 1e-3
VAL_PLAYER = "05_"    # Eğitimde hiç görülmeyen gitarist (sıfır veri sızıntısı)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GuitarTabDatasetV2(Dataset):
    def __init__(self, npz_files, seq_len=128, augment=False):
        self.samples = []
        self.augment = augment
        step = seq_len // 2 if augment else seq_len

        for path in npz_files:
            data = np.load(path)
            x, y = data["x"], data["y"]
            num_frames = x.shape[0]
            if num_frames < seq_len:
                continue
            for start in range(0, num_frames - seq_len + 1, step):
                self.samples.append((x[start:start + seq_len], y[start:start + seq_len]))

    def _apply_augmentation(self, x, y):
        x_aug, y_aug = x.copy(), y.copy()

        # 1. Kapo / Pitch-shift (+1 veya +2 yarım ton -> üst perdeleri çoğaltır)
        if np.random.rand() < 0.45:
            k = int(np.random.choice([1, 2]))
            active = y_aug > 0
            if (not np.any(active)) or (int(y_aug[active].max()) + k <= 20):
                shift_bins = k * 2
                new_x = np.zeros_like(x_aug)
                new_x[:, shift_bins:] = x_aug[:, :-shift_bins]
                x_aug = new_x
                y_aug[active] = y_aug[active] + k

        # 2. Naylon / klasik gitar tınısı simülasyonu (üst harmonik yumuşatma)
        if np.random.rand() < 0.40:
            n_bins = x_aug.shape[1]
            start_bin = np.random.randint(80, 110)
            end_scale = np.random.uniform(0.65, 0.90)
            curve = np.ones(n_bins, dtype=np.float32)
            curve[start_bin:] = np.linspace(1.0, end_scale, n_bins - start_bin, dtype=np.float32)
            x_aug = x_aug * curve[None, :]

        # 3. Hafif ses seviyesi / dinamik aralık değişimi
        if np.random.rand() < 0.60:
            x_aug = x_aug * np.random.uniform(0.88, 1.12) + np.random.uniform(-0.06, 0.06)

        # 4. Hafif dip gürültüsü
        if np.random.rand() < 0.50:
            noise_level = np.random.uniform(0.005, 0.025)
            x_aug = x_aug + np.random.normal(0, noise_level, x_aug.shape).astype(np.float32)

        # 5. Dar SpecAugment (yalnızca 1-2 yarım ton; komşu notaları silmez)
        if np.random.rand() < 0.25:
            f_width = np.random.randint(2, 5)
            f_start = np.random.randint(0, max(1, x_aug.shape[1] - f_width))
            x_aug[:, f_start:f_start + f_width] *= np.random.uniform(0.1, 0.4)

        return np.clip(x_aug, 0.0, 1.0), y_aug

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        if self.augment:
            x, y = self._apply_augmentation(x, y)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def evaluate_model(model, loader, criterion):
    model.eval()
    val_loss = 0.0
    total = correct = act_total = act_ok = 0
    tp = fp = fn = 0
    b4_gt = b4_tp = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            logits = model(x_batch)
            val_loss += criterion(logits.view(-1, 21), y_batch.view(-1)).item()

            pred = torch.argmax(logits, dim=-1)
            total += y_batch.numel()
            correct += int((pred == y_batch).sum().item())

            act = y_batch > 0
            act_total += int(act.sum().item())
            act_ok += int((pred[act] == y_batch[act]).sum().item())

            tp += int(((pred > 0) & (pred == y_batch)).sum().item())
            fp += int(((pred > 0) & (pred != y_batch)).sum().item())
            fn += int(((y_batch > 0) & (pred != y_batch)).sum().item())

            b4_mask = y_batch[:, :, 4] == 5
            b4_gt += int(b4_mask.sum().item())
            b4_tp += int((pred[:, :, 4][b4_mask] == 5).sum().item())

    avg_loss = val_loss / max(1, len(loader))
    acc = correct / max(1, total)
    act_acc = act_ok / max(1, act_total)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    b4_rec = b4_tp / max(1, b4_gt)
    return avg_loss, acc, act_acc, prec, rec, f1, b4_rec, b4_tp, b4_gt


def train():
    print(f"Egitim (v2) baslatiliyor... Cihaz: {DEVICE}")
    data_dir = DATA_DIR if glob.glob(os.path.join(DATA_DIR, "*.npz")) else "data/processed"
    if data_dir == "data/processed":
        print("UYARI: data/processed_v2 bulunamadi, data/processed kullaniliyor.")

    all_files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    if not all_files:
        raise RuntimeError("Hic .npz dosyasi bulunamadi! Once python src/preprocess.py calistirin.")

    train_files = [f for f in all_files if not os.path.basename(f).startswith(VAL_PLAYER)]
    val_files = [f for f in all_files if os.path.basename(f).startswith(VAL_PLAYER)]
    print(f"Oyuncu bazli bolunme -> Train: {len(train_files)} (00-04) | Val/Test: {len(val_files)} ({VAL_PLAYER})")

    train_ds = GuitarTabDatasetV2(train_files, seq_len=SEQ_LEN, augment=True)
    val_ds = GuitarTabDatasetV2(val_files, seq_len=SEQ_LEN, augment=False)
    print(f"Pencere sayisi -> Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = GuitarCRNNv2(n_bins=192, num_strings=6, num_classes=21, hidden_size=128, dropout=0.25).to(DEVICE)
    print(f"GuitarCRNNv2 parametre sayisi: {sum(p.numel() for p in model.parameters()):,}")

    class_weights = torch.ones(21, device=DEVICE)
    class_weights[0] = 0.50
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    os.makedirs("models", exist_ok=True)
    best_f1 = -1.0

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits.view(-1, 21), y_batch.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= max(1, len(train_loader))
        val_loss, acc, act_acc, prec, rec, f1, b4_rec, b4_tp, b4_gt = evaluate_model(model, val_loader, criterion)
        scheduler.step(f1)
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] ({dt:.1f}s, lr={lr_now:.1e}) | "
            f"TrL: {train_loss:.4f} | VL: {val_loss:.4f} | "
            f"Acc: {acc*100:.2f}% | Nota: {act_acc*100:.2f}% | "
            f"P: {prec*100:.1f}% R: {rec*100:.1f}% F1: {f1*100:.1f}% | "
            f"B:4: {b4_tp}/{b4_gt} ({b4_rec*100:.1f}%)"
        )

        if f1 > best_f1:
            best_f1 = f1
            torch.save(
                {"arch": "v2", "state_dict": model.state_dict(), "val_f1": best_f1, "epoch": epoch},
                MODEL_OUT,
            )
            print(f"  --> Yeni en iyi v2 kaydedildi: {MODEL_OUT} (F1: {best_f1*100:.2f}%)")

    ckpt = torch.load(MODEL_OUT, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    print("\n=== En Iyi v2 Final Testi (Gorulmemis Oyuncu 05_) ===")
    for tag in ["_comp", "_solo"]:
        sub = [f for f in val_files if tag in f]
        sub_ds = GuitarTabDatasetV2(sub, seq_len=SEQ_LEN, augment=False) if sub else None
        if sub_ds and len(sub_ds) > 0:
            sub_loader = DataLoader(sub_ds, batch_size=BATCH_SIZE, shuffle=False)
            _, acc, act_acc, prec, rec, f1, b4_rec, b4_tp, b4_gt = evaluate_model(model, sub_loader, criterion)
            print(
                f"  05_ {tag.upper():5s} -> Acc: {acc*100:.2f}% | Nota: {act_acc*100:.2f}% | "
                f"P: {prec*100:.1f}% R: {rec*100:.1f}% F1: {f1*100:.1f}% | "
                f"B:4: {b4_tp}/{b4_gt} ({b4_rec*100:.1f}%)"
            )


if __name__ == "__main__":
    train()
