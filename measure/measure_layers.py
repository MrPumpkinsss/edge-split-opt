"""Measure per-layer latency of an LLM on two devices and validate the pipeline latency model.

Edge  = CPU (``--edge-threads`` intra-op threads, a stand-in for an edge box).
Cloud = CUDA GPU in bf16.

Stages (``--stages``):
  identity  split forward == standard forward on each device
  layers    per-layer / embedding / head latency for every (tokens, prefix) setting
  e2e       sequential end-to-end split timing vs. the sum of per-layer medians
  pipeline  two-thread pipelined split prototype with an emulated link

Run with a Hugging Face cache that holds the model, e.g.
  HF_HOME=/path/to/hf_cache HF_HUB_OFFLINE=1 python -I measure/measure_layers.py
"""
import argparse
import copy
import json
import os
import platform
import queue
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I runs: add this folder by hand

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from splitlib import identity_check, make_context, next_token_logits, run_layers, timed  # noqa: E402


CLOUD_DEV = "cuda"  # set to "cpu" for the --tiny smoke test


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_model(name, tiny):
    if tiny:  # smoke test without touching the GPU model cache
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=997, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                          tie_word_embeddings=False)
        return Qwen2ForCausalLM(cfg).eval()
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()


def stage_layers(edge, cloud, ids, prefix, reps, warmup):
    """Per-layer latency on both devices for one (tokens, prefix) setting."""
    out = {}
    for side, model, dev in (("edge", edge, "cpu"), ("cloud", cloud, CLOUD_DEV)):
        sync = torch.cuda.synchronize if dev == "cuda" else None
        ctx = make_context(model, ids, prefix, dev)
        emb_fn = lambda: model.get_input_embeddings()(ids.to(dev))
        t_emb = timed(emb_fn, reps, warmup, sync)
        hidden = emb_fn()
        layers = []
        for layer_idx in range(model.config.num_hidden_layers):
            layers.append(timed(lambda: run_layers(model, hidden, [layer_idx], ctx), reps, warmup, sync))
        t_head = timed(lambda: next_token_logits(model, hidden), reps, warmup, sync)
        out[side] = dict(embed=t_emb, layers=layers, head=t_head)
        log(f"  {side}: embed {t_emb['median']*1e3:.2f} ms, layer median "
            f"{min(l['median'] for l in layers)*1e3:.2f}-{max(l['median'] for l in layers)*1e3:.2f} ms, "
            f"head {t_head['median']*1e3:.2f} ms")
    return out


def stage_e2e(edge, cloud, ids, prefix, splits, reps, warmup, prof):
    """Sequential split timing: edge part, host->device copy, cloud part."""
    rows = []
    L = edge.config.num_hidden_layers
    ctx_e, ctx_c = make_context(edge, ids, prefix, "cpu"), make_context(cloud, ids, prefix, CLOUD_DEV)
    for s in splits:
        edge_fn = lambda: run_layers(edge, edge.get_input_embeddings()(ids), range(0, s), ctx_e)
        t_edge = timed(edge_fn, reps, warmup)
        hidden_edge = edge_fn()
        xfer_fn = lambda: hidden_edge.to(CLOUD_DEV)
        t_xfer = timed(xfer_fn, reps, warmup, torch.cuda.synchronize if CLOUD_DEV == "cuda" else None)
        hidden_cloud = xfer_fn()
        cloud_fn = lambda: next_token_logits(cloud, run_layers(cloud, hidden_cloud, range(s, L), ctx_c))
        t_cloud = timed(cloud_fn, reps, warmup, torch.cuda.synchronize if CLOUD_DEV == "cuda" else None)
        pred_edge = prof["edge"]["embed"]["median"] + sum(l["median"] for l in prof["edge"]["layers"][:s])
        pred_cloud = sum(l["median"] for l in prof["cloud"]["layers"][s:]) + prof["cloud"]["head"]["median"]
        rows.append(dict(s=s, edge=t_edge, xfer=t_xfer, cloud=t_cloud, pred_edge=pred_edge, pred_cloud=pred_cloud))
        log(f"  e2e s={s:2d}: edge {t_edge['median']:.3f}s (pred {pred_edge:.3f}) cloud {t_cloud['median']*1e3:.2f}ms "
            f"(pred {pred_cloud*1e3:.2f}) xfer {t_xfer['median']*1e3:.2f}ms")
    return rows


def pipeline_run(edge, cloud, chunks, s, link_s, ctx_e, ctx_c, pipelined=True, cloud_delay=0.0):
    """Edge stage on CPU -> emulated link (sleep D/b) -> cloud stage on GPU, for every chunk.

    ``pipelined``: the edge may run one chunk ahead of the cloud (queue of depth 1).
    Otherwise every chunk finishes all three stages before the next one starts.
    Returns the wall-clock time and the stage timeline relative to the start.
    """
    L = edge.config.num_hidden_layers
    timeline = []

    def edge_stage(c, h):
        t0 = time.perf_counter()
        h = run_layers(edge, h, range(0, s), ctx_e)
        if s == L:  # fully local: the LM head runs on the edge and nothing is uploaded
            next_token_logits(edge, h)
            timeline.append(["edge", c, t0, time.perf_counter()])
            return None
        timeline.append(["edge", c, t0, time.perf_counter()])
        return h

    def link_cloud_stage(c, h):
        if h is None:
            return
        t0 = time.perf_counter()
        time.sleep(link_s)
        t1 = time.perf_counter()
        time.sleep(cloud_delay)  # emulated cloud contention (time-shared cloud)
        h = h.to(CLOUD_DEV)
        if CLOUD_DEV == "cuda":
            torch.cuda.synchronize()
        next_token_logits(cloud, run_layers(cloud, h, range(s, L), ctx_c))
        if CLOUD_DEV == "cuda":
            torch.cuda.synchronize()
        timeline.append(["link", c, t0, t1])
        timeline.append(["cloud", c, t1, time.perf_counter()])

    t_start = time.perf_counter()
    if not pipelined:
        for c, h in enumerate(chunks):
            link_cloud_stage(c, edge_stage(c, h))
    else:
        q = queue.Queue(maxsize=1)
        done = object()
        errors = []

        def guard(fn):
            def run():
                try:
                    fn()
                except Exception as e:  # surface worker failures in the main thread instead of hanging
                    errors.append(e)
                    while not q.empty():
                        q.get()
                    q.put(done)
            return run

        def edge_worker():
            for c, h in enumerate(chunks):
                q.put((c, edge_stage(c, h)))
            q.put(done)

        def cloud_worker():
            while True:
                item = q.get()
                if item is done:
                    return
                c, h = item
                link_cloud_stage(c, h)

        te, tc = threading.Thread(target=guard(edge_worker)), threading.Thread(target=guard(cloud_worker))
        te.start()
        tc.start()
        te.join()
        tc.join()
        if errors:
            raise errors[0]
    total = time.perf_counter() - t_start
    for row in timeline:
        row[2] -= t_start
        row[3] -= t_start
    return total, timeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="results/latency_profiles.json")
    ap.add_argument("--edge-threads", type=int, default=4)
    ap.add_argument("--tokens", type=int, nargs="+", default=[256])
    ap.add_argument("--prefix", type=int, nargs="+", default=[0])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--stages", nargs="+", default=["identity", "layers", "e2e", "pipeline"])
    ap.add_argument("--tiny", action="store_true", help="smoke test on a tiny random CPU model")
    ap.add_argument("--no-gpu", action="store_true", help="keep the cloud copy on the CPU (only useful for fully local runs)")
    ap.add_argument("--pipeline-chunks", type=int, default=6)
    ap.add_argument("--pipeline-splits", type=int, nargs="+", default=[0, 2, 4, 7, 14, 28])
    ap.add_argument("--pipeline-links", type=float, nargs="+", default=[5, 20])
    ap.add_argument("--pipeline-reps", type=int, default=2)
    ap.add_argument("--cloud-share", type=float, default=1.0,
                    help="emulate a cloud that time-shares its GPU among K streams: every cloud stage "
                         "is slowed down by (K - 1) times its own compute time")
    ap.add_argument("--cloud-profile", default="results/latency_profiles.json",
                    help="per-layer cloud latencies used by --cloud-share")
    ap.add_argument("--e2e-reps", type=int, default=3)
    ap.add_argument("--e2e-warmup", type=int, default=1)
    ap.add_argument("--e2e-settings", nargs="+", default=None, help="profile keys for the e2e stage (default: all)")
    args = ap.parse_args()

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=1)

    torch.set_num_threads(args.edge_threads)
    has_gpu = torch.cuda.is_available() and not args.tiny and not args.no_gpu
    global CLOUD_DEV
    CLOUD_DEV = "cuda" if has_gpu else "cpu"
    log(f"torch {torch.__version__}, gpu: {has_gpu}, edge threads: {torch.get_num_threads()}")
    edge = load_model(args.model, args.tiny)
    cloud = copy.deepcopy(edge).to("cuda") if has_gpu else copy.deepcopy(edge)
    cfg = edge.config
    meta = dict(model="tiny-random" if args.tiny else args.model, torch=torch.__version__,
                edge=dict(device="cpu", threads=args.edge_threads), cloud=dict(device="cuda" if has_gpu else "cpu",
                name=torch.cuda.get_device_name(0) if has_gpu else "cpu"),
                hidden_size=cfg.hidden_size, num_layers=cfg.num_hidden_layers, dtype="bfloat16" if not args.tiny else "float32",
                payload_bytes_per_token=cfg.hidden_size * (2 if not args.tiny else 4))
    results = dict(meta=meta)
    meta["edge"]["name"] = os.environ.get("PROCESSOR_IDENTIFIER", platform.processor())

    with torch.no_grad():
        if "identity" in args.stages:
            log("identity check ...")
            results["identity"] = {}
            for dev in (["cpu", "cuda"] if has_gpu else ["cpu"]):
                results["identity"][dev] = identity_check(
                    edge, torch.randint(0, cfg.vocab_size, (1, 64), generator=torch.Generator().manual_seed(0)), 0, dev)
                log(f"  {dev}: {results['identity'][dev]}")
            edge.to("cpu")
            save()

        if "layers" in args.stages:
            log("per-layer latency ...")
            results["profiles"] = {}
            for m in args.tokens:
                for prefix in args.prefix:
                    key = f"m{m}_P{prefix}"
                    log(f" setting {key}")
                    ids = torch.randint(0, cfg.vocab_size, (1, m), generator=torch.Generator().manual_seed(0))
                    prof = stage_layers(edge, cloud, ids, prefix, args.reps, args.warmup)
                    prof.update(tokens=m, prefix=prefix, edge_threads=args.edge_threads)
                    results["profiles"][key] = prof
                    save()

        if "e2e" in args.stages and "layers" in args.stages:
            log("sequential end-to-end split timing ...")
            results["e2e"] = []
            for key, prof in results["profiles"].items():
                if args.e2e_settings and key not in args.e2e_settings:
                    continue
                L = cfg.num_hidden_layers
                splits = sorted({0, L // 4, L // 2, 3 * L // 4, L})
                ids = torch.randint(0, cfg.vocab_size, (1, prof["tokens"]), generator=torch.Generator().manual_seed(0))
                results["e2e"].append(dict(setting=key, rows=stage_e2e(edge, cloud, ids, prof["prefix"], splits,
                                                                     args.e2e_reps, args.e2e_warmup, prof)))
                save()

        if "pipeline" in args.stages:
            log("pipelined split prototype ...")
            results["pipeline"] = []
            m, n = args.tokens[0], args.pipeline_chunks
            g = torch.Generator().manual_seed(1)
            ids = torch.randint(0, cfg.vocab_size, (n, m), generator=g)
            chunks = [h[None] for h in edge.get_input_embeddings()(ids)]  # one (1, m, d) chunk each
            prefix = args.prefix[0]
            ctx_e, ctx_c = make_context(edge, ids[:1], prefix, "cpu"), make_context(cloud, ids[:1], prefix,
                                                                                      "cuda" if has_gpu else "cpu")
            payload = chunks[0].numel() * chunks[0].element_size()
            cloud_ms = None
            if args.cloud_share != 1.0:  # measured cloud compute of layers >= s (+ head), used as the delay scale
                prof = json.load(open(args.cloud_profile))["profiles"][f"m{m}_P{prefix}"]["cloud"]
                cloud_ms = np.cumsum([l["median"] for l in prof["layers"]][::-1])[::-1] + prof["head"]["median"]
            for s in [x for x in args.pipeline_splits if x <= cfg.num_hidden_layers]:
                for mbps in args.pipeline_links:
                    link_s = payload / (mbps * 1e6 / 8)
                    cloud_delay = 0.0
                    if cloud_ms is not None and s < cfg.num_hidden_layers:
                        cloud_delay = (args.cloud_share - 1.0) * float(cloud_ms[s])
                    for mode in ("seq", "pipe"):
                        times, tl = [], None
                        for _ in range(args.pipeline_reps):
                            total, timeline = pipeline_run(edge, cloud, chunks, s, link_s, ctx_e, ctx_c,
                                                           pipelined=(mode == "pipe"),
                                                           cloud_delay=cloud_delay)
                            times.append(total)
                            tl = timeline
                        t = torch.tensor(times)
                        results["pipeline"].append(dict(tokens=m, prefix=prefix, s=s, mbps=mbps, mode=mode, n=n,
                                                        cloud_share=args.cloud_share, cloud_delay_ms=cloud_delay * 1e3,
                                                        payload_bytes=payload, link_s=link_s,
                                                        total=dict(median=float(t.median()), min=float(t.min()),
                                                                   samples=times), timeline=tl))
                        log(f"  s={s:2d} B={mbps:5.1f}Mbps {mode:4s}: median {t.median():.3f}s")
                        save()
    save()
    log("wrote", args.out)


if __name__ == "__main__":
    main()
