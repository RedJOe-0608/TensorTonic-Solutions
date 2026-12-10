import torch

def multi_head_attention(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    num_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as hidden_states.
    """
    x = hidden_states
    batch_size, seq_len, d_out = x.shape
    
    queries = x @ w_q  # (batch_size, seq_length, d_out)
    keys = x @ w_k
    values = x @ w_v

    head_dim = d_out // num_heads

    # reshape
    queries = queries.reshape(batch_size, seq_len, num_heads, head_dim)
    keys = keys.reshape(batch_size, seq_len, num_heads, head_dim)
    values = values.reshape(batch_size, seq_len, num_heads, head_dim)

    # transpose
    queries = queries.transpose(1, 2)
    keys = keys.transpose(1, 2)
    values = values.transpose(1, 2)
    
    attention_scores = queries @ keys.transpose(-2, -1)

    if causal:
        masked = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        attention_scores = attention_scores.masked_fill(masked.bool(), -torch.inf)

    attention_weights = torch.softmax(attention_scores / head_dim ** 0.5, dim=-1)

    context_vector = attention_weights @ values #(batch_size, num_heads, seq_len, d_out)

    context_vector = context_vector.transpose(1, 2)

    context_vector = context_vector.reshape(batch_size, seq_len, d_out)

    return context_vector @ w_o
    
