"""Cached decode must preserve absolute RoPE positions, not just cache lengths."""

import pytest
import torch

from open_mythos.main import GQAttention, MLAttention, MythosConfig, precompute_rope_freqs


@pytest.mark.parametrize("kind", ["gqa", "mla"])
@pytest.mark.parametrize("prefix_length", [1, 3, 7])
def test_cached_decode_matches_full_causal_attention_and_detects_position_reset(
    kind, prefix_length
):
    torch.manual_seed(17)
    cfg = MythosConfig(
        dim=64, n_heads=4, n_kv_heads=2, attn_type=kind,
        kv_lora_rank=16, q_lora_rank=32, qk_rope_head_dim=8,
        qk_nope_head_dim=8, v_head_dim=8, dropout=0,
    )
    attention = (GQAttention(cfg) if kind == "gqa" else MLAttention(cfg)).eval()
    rope_dim = cfg.dim // cfg.n_heads if kind == "gqa" else cfg.qk_rope_head_dim
    length = prefix_length + 2
    freqs = precompute_rope_freqs(rope_dim, length)
    x = torch.randn(2, length, cfg.dim)
    mask = torch.triu(torch.full((1, 1, length, length), -torch.inf), diagonal=1)
    cache, reset_cache = {}, {}
    with torch.no_grad():
        full = attention(x, freqs, mask=mask)
        prefix = attention(
            x[:, :prefix_length], freqs[:prefix_length],
            mask=mask[:, :, :prefix_length, :prefix_length],
            kv_cache=cache,
        )
        attention(
            x[:, :prefix_length], freqs[:prefix_length],
            mask=mask[:, :, :prefix_length, :prefix_length],
            kv_cache=reset_cache,
        )
        decoded, reset = [], []
        for position in range(prefix_length, length):
            token = x[:, position : position + 1]
            decoded.append(attention(
                token, freqs[position : position + 1], kv_cache=cache,
            ))
            reset.append(attention(token, freqs[:1], kv_cache=reset_cache))
    torch.testing.assert_close(prefix, full[:, :prefix_length], rtol=1e-5, atol=1e-6)
    decoded = torch.cat(decoded, dim=1)
    torch.testing.assert_close(decoded, full[:, prefix_length:], rtol=1e-5, atol=1e-6)
    # A shape-correct table starting again at position zero must be observable.
    assert not torch.allclose(torch.cat(reset, dim=1), decoded, rtol=1e-5, atol=1e-6)
    key = "k" if kind == "gqa" else "k_rope"
    assert cache["default"][key].shape[1] == length
