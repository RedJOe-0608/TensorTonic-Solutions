import torch

def multi_query_attention(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    num_query_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Returns an attention tensor with the same shape as hidden_states.
    """
    x = hidden_states
    batch_size, seq_len, d_in = x.shape
    # d_out_kv = d_in / num_query_heads
    queries = x @ w_q #(batch_size, seq_len, d_in) x (d_in, d_out_q) = (batch_size, seq_len, d_out)
    keys = x @ w_k    #(batch_size, seq_len, d_in) x (d_in, d_out_kv) =(batch_size, seq_len, d_out_kv)
    values = x @ w_v  #(batch_size, seq_len, d_in) x (d_in, d_out_kv) =(batch_size, seq_len, d_out_kv)

    head_dim = d_in // num_query_heads
    #reshape
    queries = queries.reshape(batch_size, seq_len, num_query_heads, head_dim)
    keys = keys.reshape(batch_size, seq_len, 1, head_dim)
    values = values.reshape(batch_size, seq_len, 1, head_dim)

    #transpose
    queries = queries.transpose(1, 2)
    keys = keys.transpose(1, 2)
    values =  values.transpose(1, 2)

    attention_scores = queries @ keys.transpose(-2, -1) #(batch_size, num_query_heads, seq_len, head_dim) x (batch_size, 1, head_dim, seq_len) ----- this works because of brodcasting!

    if causal:
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        attention_scores = attention_scores.masked_fill(mask.bool(), -torch.inf)

    attention_weights = torch.softmax(attention_scores / head_dim ** 0.5, dim=-1)

    context_vector = attention_weights @ values

    context_vector = context_vector.transpose(1, 2)
    context_vector = context_vector.reshape(batch_size, seq_len, d_in)

    return context_vector @ w_o
    
