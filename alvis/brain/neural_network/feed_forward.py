"""Position-wise feed-forward network used inside each Transformer block."""
from torch import nn

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, bias: bool = True) -> None:
        super().__init__()
        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model and d_ff must be positive.")
        self.input_projection = nn.Linear(d_model, d_ff, bias=bias)
        self.activation = nn.GELU()
        self.output_projection = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states):
        return self.dropout(self.output_projection(self.activation(self.input_projection(hidden_states))))
