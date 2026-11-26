"""Loaders for the public traces used in the experiments.

* UCC 5G production-network dataset (Raca et al., MMSys 2020), file-download sessions:
  G-NetTrack Pro logs with one sample per second, ``DL_bitrate`` in kbit/s.  The uplink column
  is not a real measurement, so the downlink throughput series is used as the time-varying
  capacity of the shared link (after rescaling to a target mean rate).
* Azure LLM inference traces (Azure/AzurePublicDataset): per request the number of input
  (context) tokens, used to draw the chunk counts n_i = ceil(context / chunk size).
"""
import glob
import os

import numpy as np
import pandas as pd

DATA_HELP = "The public traces are downloaded once; see the section \"Data\" of README.md."


def _gnettrack_seconds(values):
    """G-NetTrack timestamps 'YYYY.MM.DD_hh.mm.ss' -> POSIX seconds (nan when unparseable)."""
    import datetime
    out = np.full(len(values), np.nan)
    for k, v in enumerate(values):
        try:
            date, clock = str(v).strip().replace(":", ".").split("_")
            y, mo, d, h, mi, s = (int(x) for x in date.split(".") + clock.split("."))
            out[k] = datetime.datetime(y, mo, d, h, mi, s).timestamp()
        except ValueError:
            pass
    return out


def load_5g_traces(root, min_samples=300):
    """One-second throughput series of every file-download session with at least ``min_samples``
    active seconds.  Returns a list of dicts: name, scenario, seconds (relative), mbps, modes.

    Only seconds in state ``D`` (a download in progress) with a positive rate are kept, so the
    series concatenates the active bursts of a session and skips the idle gaps.
    """
    traces = []
    base = os.path.join(root, "data", "ucc_5g", "5G-production-dataset", "Download")
    if not os.path.isdir(base):
        raise SystemExit(f"No 5G sessions under {base}. {DATA_HELP}")
    for scenario in ("Static", "Driving"):
        for f in sorted(glob.glob(os.path.join(base, scenario, "*.csv"))):
            df = pd.read_csv(f, low_memory=False)
            dl = pd.to_numeric(df["DL_bitrate"], errors="coerce").to_numpy() / 1e3  # kbit/s -> Mbit/s
            state = df["State"].astype(str).str.strip().to_numpy()
            ts = _gnettrack_seconds(df["Timestamp"].to_numpy())
            keep = (state == "D") & np.isfinite(dl) & (dl > 0) & np.isfinite(ts)
            dl, ts = dl[keep], ts[keep]
            if len(dl) < max(min_samples, 1):
                continue
            sec = ts - ts.min()
            # one value per second (median over duplicate rows)
            grid = np.floor(sec).astype(int)
            uniq, inv = np.unique(grid, return_inverse=True)
            mbps = np.array([np.median(dl[inv == k]) for k in range(len(uniq))])
            modes = "|".join(sorted(set(df["NetworkMode"].astype(str).str.strip())))
            traces.append(dict(name=os.path.basename(f), scenario=scenario, seconds=(uniq - uniq.min()).astype(float),
                               mbps=mbps, modes=modes))
    return traces


def rescale_trace(mbps, mean_mbps):
    """Rescale a throughput series to the target mean (the dataset's absolute rates depend on the
    operator plan; the optimiser only cares about rate relative to compute and payload)."""
    return mbps * (mean_mbps / mbps.mean())


def trace_stats(mbps):
    x = np.asarray(mbps, dtype=float)
    lx = np.log(x)
    ac1 = np.corrcoef(lx[1:], lx[:-1])[0, 1]
    return dict(mean=x.mean(), cv=x.std() / x.mean(), p10=np.percentile(x, 10), p50=np.percentile(x, 50),
                p90=np.percentile(x, 90), min=x.min(), max=x.max(), lag1_log_ac=ac1,
                deep_fades=float(np.mean(x < 0.1 * x.mean())))


def load_context_lengths(root, kind="conv"):
    """Input token counts of every request in one Azure LLM inference trace."""
    path = os.path.join(root, "data", "azure_llm_trace", f"AzureLLMInferenceTrace_{kind}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. {DATA_HELP}")
    return pd.read_csv(path)["ContextTokens"].to_numpy(dtype=float)


def chunk_counts(lengths, chunk_tokens):
    return np.ceil(np.asarray(lengths, dtype=float) / chunk_tokens)
