import os
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    from src.model import GuitarCRNN
except ImportError:
    from model import GuitarCRNN

# Eğitim Hiperparametreleri
BATCH_SIZE = 32
SEQ_LEN = 128          # ~3 saniyelik zaman penceresi (128 * 512 / 22050)
EPOCHS = 30
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GuitarTabDataset(Dataset):
    def __init__(self, npz_files, seq_len=128, augment=False):
        self.samples = []
        self.seq_len = seq_len
        self.augment = augment

        # Eğitimde %50 örtüşme (veriyi 2 katına çıkarır), doğrulamada örtüşmesiz
        step = seq_len // 2 if augment else seq_len

        for path in npz_files:
            data = np.load(path)
            x = data["x"]  # (Total_Frames, 192)
            y = data["y"]  # (Total_Frames, 6)

            num_frames = x.shape[0]
            for start in range(0, num_frames - seq_len, step):
                self.samples.append((
                    x[start:start + seq_len],
                    y[start:start + seq_len]
                ))

    def _apply_augmentation(self, x):
        x_aug = x.copy()

        # 1. Ses seviyesi / mikrofon mesafesi simülasyonu (Gain jitter)
        if np.random.rand() < 0.7:
            gain_shift = np.random.uniform(-0.08, 0.08)
            x_aug = x_aug + gain_shift

        # 2. Oda uğultusu / telefon dip sesi simülasyonu (Gaussian noise)
        if np.random.rand() < 0.7:
            noise_level = np.random.uniform(0.01, 0.035)
            x_aug = x_aug + np.random.normal(0, noise_level, x_aug.shape).astype(np.float32)

        # 3. Telefon mikrofonu EQ / frekans kaybı simülasyonu (SpecAugment)
        if np.random.rand() < 0.5:
            num_masks = np.random.randint(1, 3)
            for _ in range(num_masks):
                f_width = np.random.randint(4, 14)
                f_start = np.random.randint(0, max(1, x_aug.shape[1] - f_width))
                x_aug[:, f_start:f_start + f_width] *= np.random.uniform(0.0, 0.3)

        return np.clip(x_aug, 0.0, 1.0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        if self.augment:
            x = self._apply_augmentation(x)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def compute_metrics(preds, targets):
    pred_classes = torch.argmax(preds, dim=-1)  # (Batch, Seq, 6)
    correct = (pred_classes == targets).float().mean().item()

    active_mask = targets > 0
    if active_mask.sum() > 0:
        active_acc = (pred_classes[active_mask] == targets[active_mask]).float().mean().item()
    else:
        active_acc = 0.0

    return correct, active_acc


def train():
    print(f"Egitim baslatiliyor... Kullanilan cihaz: {DEVICE}")
    all_files = sorted(glob.glob("data/processed/*.npz"))

    if len(all_files) == 0:
        raise RuntimeError("data/processed klasorunde .npz dosyasi bulunamadi! Once preprocess.py calistirin.")

    split_idx = int(len(all_files) * 0.8)
    train_files = all_files[:split_idx]
    val_files = all_files[split_idx:]

    train_dataset = GuitarTabDataset(train_files, seq_len=SEQ_LEN, augment=True)
    val_dataset = GuitarTabDataset(val_files, seq_len=SEQ_LEN, augment=False)

    print(f"Egitim penceresi sayisi: {len(train_dataset)} | Dogrulama penceresi sayisi: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = GuitarCRNN(n_bins=192, num_strings=6, num_classes=21, hidden_size=128).to(DEVICE)

    # 0.25 yerine 0.45: hayalet nota üretimini azaltır
    class_weights = torch.ones(21, device=DEVICE)
    class_weights[0] = 0.45
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    os.makedirs("models", exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()

            logits = model(x_batch)
            loss = criterion(logits.view(-1, 21), y_batch.view(-1))
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        val_acc_total = 0.0
        val_note_acc_total = 0.0

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
                logits = model(x_batch)
                loss = criterion(logits.view(-1, 21), y_batch.view(-1))
                val_loss += loss.item()

                acc, note_acc = compute_metrics(logits, y_batch)
                val_acc_total += acc
                val_note_acc_total += note_acc

        val_loss /= len(val_loader)
        val_acc_total /= len(val_loader)
        val_note_acc_total /= len(val_loader)

        scheduler.step(val_loss)

        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Genel Acc: {val_acc_total*100:.2f}% | Nota Isabeti: {val_note_acc_total*100:.2f}%"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/best_crnn.pth")
            print("  --> Yeni en iyi model kaydedildi: models/best_crnn.pth")


if __name__ == "__main__":
    train()