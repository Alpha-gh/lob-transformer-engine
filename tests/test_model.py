import torch

from src.models.lob_transformer import LOBTransformer


def test_lob_transformer_forward_shape():
    model = LOBTransformer(
        in_features=57,
        d_model=128,
        n_heads=4,
        n_layers=4,
        seq_len=100,
        num_horizons=3,
        num_classes=3,
        dropout=0.15,
    )
    model.eval()
    x = torch.randn(8, 100, 57)
    logits = model(x)
    assert logits.shape == (8, 3, 3)
    assert not torch.isnan(logits).any()


def test_lob_transformer_return_attention_shape_and_causality():
    model = LOBTransformer(
        in_features=57,
        d_model=128,
        n_heads=4,
        n_layers=4,
        seq_len=100,
        num_horizons=3,
        num_classes=3,
        dropout=0.15,
    )
    model.eval()
    B, T, C = 4, 100, 57
    x = torch.randn(B, T, C)
    logits, attn = model(x, return_attention=True)

    assert logits.shape == (B, 3, 3)
    assert attn.shape == (B, 4, T, T)

    # Upper triangle (future keys j > query i) must be strictly 0.0
    upper_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    assert torch.allclose(attn[:, :, upper_mask], torch.zeros_like(attn[:, :, upper_mask]))


def test_lob_transformer_causal_masking_no_future_leakage():
    torch.manual_seed(0)
    model = LOBTransformer(
        in_features=57,
        d_model=128,
        n_heads=4,
        n_layers=4,
        seq_len=100,
        num_horizons=3,
        num_classes=3,
        dropout=0.0,
    )
    model.eval()

    x = torch.randn(2, 100, 57)
    x_future_corrupted = x.clone()
    x_future_corrupted[:, 50:, :] = torch.randn(2, 50, 57) * 100.0

    # 1. Feeding prefix [:50] vs full sequence should produce identical logits at t=49
    #    if we slice the full forward pass at t=49; and modifying [50:] must not affect [:50]
    with torch.no_grad():
        logits_prefix = model(x[:, :50, :])
        logits_prefix_from_corrupted = model(x_future_corrupted[:, :50, :])
        assert torch.allclose(logits_prefix, logits_prefix_from_corrupted, atol=1e-6)

        # Also inspect intermediate causal representations across stem + all transformer blocks
        def encode_hidden(inp: torch.Tensor) -> torch.Tensor:
            log_dt = inp[:, :, model.LOG_DT_INDEX : model.LOG_DT_INDEX + 1]
            h = model.spatial_stem(inp) + model.time2vec(log_dt) + model.pos_emb[:, : inp.shape[1], :]
            for block in model.blocks:
                h = block(h, return_attention=False)
            return h

        h_orig = encode_hidden(x)
        h_corr = encode_hidden(x_future_corrupted)

        assert torch.allclose(h_orig[:, :50, :], h_corr[:, :50, :], atol=1e-5)
        assert not torch.allclose(h_orig[:, 50:, :], h_corr[:, 50:, :], atol=1e-5)
