"""PyTorch model definition."""
import torch.nn as nn

from .config import DROPOUT, HIDDEN_SIZE


class TicketClassifier(nn.Module):
    def __init__(self, input_size, num_classes, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        return self.net(x)
