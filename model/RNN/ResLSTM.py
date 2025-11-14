# reslstm_skeleton.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualLSTMBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim * 2, input_dim) if input_dim != hidden_dim * 2 else nn.Identity()

    def forward(self, x):
        residual = x
        out, _ = self.lstm(x)
        out = self.norm(out)
        out = self.dropout(out)
        out = self.proj(out)
        return residual + out


class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.att = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1)
        )

    def forward(self, x):
        # x: (N, T, D)
        w = torch.softmax(self.att(x), dim=1)  # (N, T, 1)
        return torch.sum(x * w, dim=1)


class Model(nn.Module):
    def __init__(self, num_class: int,
                 in_channels: int = 3,
                 num_person: int = 1,
                 num_point: int = 14,
                 hidden_dim=256, num_blocks=3, num_classes=6):
        super().__init__()
        input_dim = num_point * in_channels
        self.embed = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

        self.blocks = nn.ModuleList([
            ResidualLSTMBlock(hidden_dim, hidden_dim // 2) for _ in range(num_blocks)
        ])

        self.pool = AttentionPooling(hidden_dim)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        # x: (N, C, T, V, M)
        N, C, T, V, M = x.shape
        x = x.permute(0, 4, 2, 3, 1)  # (N, M,T, V, C)
        x = x.reshape(N * M, T, V * C)  # (NM, T, V*C)
        x = self.embed(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.pool(x)  # (NM, D)
        x = x.reshape(N, M, -1)  # (N, M, D)
        x = torch.mean(x, dim=1)  # (N, D)
        return self.fc(x)


if __name__ == '__main__':
    model = Model(in_channels=3, num_class=6)
    x = torch.randn(10, 3, 100, 14, 2)
    y = model(x)
    print(y.size())
