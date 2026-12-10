import torch

def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask = None,
) -> torch.Tensor:
    """
    Returns a float32 attention tensor with shape (batch, query length, value width).
    """

    d_k = key.shape[-1]
    attention_scores = query @ key.transpose(-2, -1)

    if mask is not None:
        attention_scores = attention_scores.masked_fill(mask.bool(), -torch.inf)
         
    attention_weights = torch.softmax(attention_scores / d_k ** 0.5, dim=-1)

    context_vector = attention_weights @ value
    return context_vector
    