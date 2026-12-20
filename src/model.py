import torch
import torch.nn as nn


class GuitarCRNN(nn.Module):
    """Mevcut v1 modeli (models/best_crnn.pth ile geriye dönük uyumluluk için korunmuştur)."""
    def __init__(self, n_bins=192, num_strings=6, num_classes=21, hidden_size=128):
        super(GuitarCRNN, self).__init__()
        self.num_strings = num_strings
        self.num_classes = num_classes

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),

            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),

            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),
            nn.Dropout(0.25)
        )

        cnn_out_dim = 128 * (n_bins // 8)

        self.bigru = nn.GRU(
            input_size=cnn_out_dim,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_strings * num_classes)
        )

    def forward(self, x):
        batch_size, time_steps, _ = x.size()
        x = x.unsqueeze(1)
        features = self.cnn(x)
        features = features.permute(0, 2, 1, 3).contiguous()
        features = features.view(batch_size, time_steps, -1)
        rnn_out, _ = self.bigru(features)
        logits = self.fc(rnn_out)
        return logits.view(batch_size, time_steps, self.num_strings, self.num_classes)


class GuitarCRNNv2(nn.Module):
    """
    Yüksek frekans çözünürlüklü v2 mimarisi (~945K parametre).
    Tek frekans havuzlaması (192 -> 96) ile yarım ton başına 1 ayrı bant korunur.
    """
    def __init__(self, n_bins=192, num_strings=6, num_classes=21, hidden_size=128, dropout=0.25):
        super(GuitarCRNNv2, self).__init__()
        self.num_strings = num_strings
        self.num_classes = num_classes

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(1, 2)),  # 192 -> 96 (1 bin / yarım ton)

            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Dropout2d(0.15),

            nn.Conv2d(64, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),

            nn.Conv2d(64, 8, kernel_size=(1, 1)),
            nn.BatchNorm2d(8),
            nn.GELU(),
        )

        flat_dim = 8 * (n_bins // 2)  # 768
        self.proj = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.bigru = nn.GRU(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_strings * num_classes),
        )

    def forward(self, x):
        batch_size, time_steps, _ = x.size()
        features = self.cnn(x.unsqueeze(1))
        features = features.permute(0, 2, 1, 3).contiguous()
        features = features.view(batch_size, time_steps, -1)
        features = self.proj(features)
        rnn_out, _ = self.bigru(features)
        logits = self.fc(rnn_out)
        return logits.view(batch_size, time_steps, self.num_strings, self.num_classes)


def load_crnn_model(model_path, device, n_bins=192, num_strings=6, num_classes=21, hidden_size=128):
    """Hem v1 (best_crnn.pth) hem v2 (best_crnn_v2.pth) ağırlıklarını otomatik yükler."""
    ckpt = torch.load(model_path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        arch = ckpt.get("arch", "v2")
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt
        arch = "v2" if any(k.startswith("proj.") for k in state_dict.keys()) else "v1"

    cls = GuitarCRNNv2 if arch == "v2" else GuitarCRNN
    model = cls(
        n_bins=n_bins,
        num_strings=num_strings,
        num_classes=num_classes,
        hidden_size=hidden_size,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


if __name__ == "__main__":
    dummy = torch.randn(4, 128, 192)
    m1, m2 = GuitarCRNN(), GuitarCRNNv2()
    print("v1:", m1(dummy).shape, "params:", sum(p.numel() for p in m1.parameters()))
    print("v2:", m2(dummy).shape, "params:", sum(p.numel() for p in m2.parameters()))
