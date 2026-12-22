"""PyTorch model definition matching the trained 3-layer MLP weights."""
import torch.nn as nn

from .config import DROPOUT_1, DROPOUT_2, HIDDEN_1, HIDDEN_2


class TicketClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_1),
            nn.ReLU(),
            nn.Dropout(DROPOUT_1),
            nn.Linear(HIDDEN_1, HIDDEN_2),
            nn.ReLU(),
            nn.Dropout(DROPOUT_2),
            nn.Linear(HIDDEN_2, num_classes),
        )

    def forward(self, x):
        return self.network(x)
