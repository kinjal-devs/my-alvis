"""Pre-normalized decoder Transformer block with residual connections."""
from torch import nn
from .attention import CausalSelfAttention
from .feed_forward import FeedForward
from .normalization import make_layer_norm

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, layer_norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.attention_norm = make_layer_norm(d_model, layer_norm_eps)
        self.attention = CausalSelfAttention(d_model, n_heads, dropout)
        self.feed_forward_norm = make_layer_norm(d_model, layer_norm_eps)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

    def forward(self, hidden_states, attention_mask=None):
        hidden_states = hidden_states + self.attention(self.attention_norm(hidden_states), attention_mask)
        hidden_states = hidden_states + self.feed_forward(self.feed_forward_norm(hidden_states))
        return hidden_states
