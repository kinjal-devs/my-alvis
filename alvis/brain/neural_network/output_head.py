"""Vocabulary projection that produces next-token logits."""
from torch import nn

class LanguageModelHead(nn.Module):
    def __init__(self, d_model: int, vocab_size: int, bias: bool = False) -> None:
        super().__init__()
        if d_model <= 0 or vocab_size <= 0:
            raise ValueError("d_model and vocab_size must be positive.")
        self.projection = nn.Linear(d_model, vocab_size, bias=bias)

    def forward(self, hidden_states):
        return self.projection(hidden_states)
