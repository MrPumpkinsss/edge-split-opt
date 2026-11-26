"""Helpers to run a transformer layer-by-layer across two devices (edge = CPU, cloud = GPU).

The split forward re-uses the model's own decoder layers and mask construction, so that
running layers ``[0, s)`` on one device and ``[s, L)`` on another reproduces the standard
forward pass bit-for-bit when both halves run on the same device (checked in
:func:`identity_check`).
"""
import time

import torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask


def make_context(model, ids, prefix_len=0, device="cpu", seed=0):
    """Everything decoder layers need on ``device``: positions, rotary tables, mask, KV prefix."""
    cfg = model.config
    ids = ids.to(device)
    emb = model.get_input_embeddings()(ids)
    pos = torch.arange(prefix_len, prefix_len + ids.shape[1], device=device)[None]
    pos_emb = model.model.rotary_emb(emb, pos)
    cache = None
    if prefix_len > 0:
        cache = DynamicCache()
        g = torch.Generator().manual_seed(seed)
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        shape = (1, cfg.num_key_value_heads, prefix_len, head_dim)
        for layer_idx in range(cfg.num_hidden_layers):
            k = torch.randn(shape, generator=g).to(device=device, dtype=emb.dtype)
            cache.update(k, k, layer_idx)
    mask = create_causal_mask(
        config=cfg,
        inputs_embeds=emb,
        attention_mask=None,
        past_key_values=cache,
        position_ids=pos,
    )
    return dict(position_ids=pos, position_embeddings=pos_emb, attention_mask=mask,
                past_key_values=cache)


def run_layers(model, hidden, layers, ctx):
    for layer_idx in layers:
        hidden = model.model.layers[layer_idx](
            hidden,
            attention_mask=ctx["attention_mask"],
            position_ids=ctx["position_ids"],
            past_key_values=ctx["past_key_values"],
            use_cache=False,
            position_embeddings=ctx["position_embeddings"],
        )
    return hidden


def next_token_logits(model, hidden):
    """Final norm + LM head on the last position only (what prefill needs for the next token)."""
    return model.lm_head(model.model.norm(hidden[:, -1:]))


def split_forward(models, ids, s, prefix_len=0, devices=("cpu", "cpu")):
    """Layers ``[0, s)`` on ``devices[0]``, ``[s, L)`` plus the head on ``devices[1]``."""
    edge, cloud = models
    L = edge.config.num_hidden_layers
    ctx_e = make_context(edge, ids, prefix_len, devices[0])
    ctx_c = make_context(cloud, ids, prefix_len, devices[1])
    hidden = edge.get_input_embeddings()(ids.to(devices[0]))
    hidden = run_layers(edge, hidden, range(0, s), ctx_e)
    hidden = hidden.to(devices[1])
    hidden = run_layers(cloud, hidden, range(s, L), ctx_c)
    return next_token_logits(cloud, hidden)


@torch.no_grad()
def identity_check(model, ids, prefix_len, device):
    """Split forward at s=0 and s=L must match the standard forward on the same device."""
    model.to(device).eval()
    ref = model(input_ids=ids.to(device), past_key_values=(
        make_context(model, ids, prefix_len, device)["past_key_values"] if prefix_len else None)).logits[:, -1]
    out = {}
    for s in (0, model.config.num_hidden_layers):
        got = split_forward((model, model), ids, s, prefix_len, (device, device))
        out[f"s={s}"] = dict(max_abs_diff=float((got - ref).abs().max()),
                             argmax_match=bool((got.argmax(-1) == ref.argmax(-1)).all()))
    return out


def timed(fn, reps, warmup, sync=None):
    """Median / mean / std of ``fn`` wall-clock time in seconds."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        if sync:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        samples.append(time.perf_counter() - t0)
    t = torch.tensor(samples)
    return dict(median=float(t.median()), mean=float(t.mean()), std=float(t.std()) if reps > 1 else 0.0,
                min=float(t.min()), samples=samples)
