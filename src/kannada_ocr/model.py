"""The line recogniser: a small CNN, two bidirectional LSTM layers and a linear layer, for CTC."""

from __future__ import annotations

import torch
from torch import nn

from .text import NUM_CLASSES


def _block(c_in: int, c_out: int, kernel: tuple[int, int] = (3, 3), pad: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, padding=pad, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)
    )


class CRNN(nn.Module):
    """B x 1 x 48 x W -> B x W/4 x classes (log-probabilities).

    Height is pooled away (48 -> 1) while width is only divided by four: an akshara such as "ಷ್ಟ್ರೀ"
    is one printed shape but six code points, and CTC needs at least one step for each of them.
    """

    def __init__(self, hidden: int = 224, classes: int = NUM_CLASSES):
        super().__init__()
        self.cnn = nn.Sequential(
            # strided first layer: full-resolution convolutions were most of the training time
            nn.Conv2d(1, 48, 5, stride=2, padding=2, bias=False),  # 24 x W/2
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            _block(48, 64),
            nn.MaxPool2d(2),  # 12 x W/4
            _block(64, 128),
            _block(128, 128),
            nn.MaxPool2d((2, 1)),  # 6
            _block(128, 192),
            _block(192, 192),
            nn.MaxPool2d((2, 1)),  # 3
            _block(192, 256, (3, 1), pad=0),  # 1
        )
        self.drop = nn.Dropout(0.1)
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.head = nn.Linear(2 * hidden, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).squeeze(2).transpose(1, 2)  # B x T x 256
        h, _ = self.rnn(self.drop(f))
        return self.head(h).log_softmax(-1)
