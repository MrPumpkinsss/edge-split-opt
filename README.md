# Joint split-point and bandwidth optimization for pipelined edge–cloud LLM inference

Code for the COMP 6704 (Advanced Topics in Optimization, PolyU Fall 2026) individual assignment.

An LLM is split between an edge device (first `s` layers) and a cloud (remaining layers). A prompt is
processed in chunks that are pipelined across the two stages. We decide, for every device, how many layers
stay on the edge and how the shared uplink is divided, so that the weighted latency of a request is minimal:

```
min  Σ_i w_i T_i(s_i, b_i)      s.t.  Σ_i b_i ≤ B,   Σ_i C_i(s_i)/P_i ≤ ρ (cloud time share),   s_i ∈ {0,…,L}
T_i = E_i(s_i) + X_i + (n_i − 1)·max{E_i(s_i), X_i},     X_i = C_i(s_i) + D/b_i        (Eq. 1 of the report)
```

The code contains the latency measurement and prototype, the solvers (barrier interior-point method with
damped Newton steps, nine first-order methods, Lagrangian dual ascent, ADMM), the integer layer (round-and-refine,
exact search with Lagrangian bound pruning, alternating scheme), the online policies, and every script that
produces the tables and figures of the report.

The report of the assignment names this repository as the place of the code. Every table and figure of the report
is rebuilt from the stored results (`results/*.json`) on a CPU. The experiments of step 3 read the public traces
of the section "Data". The latency measurement in step 2 is the only part that needs a GPU.

## Layout

```
paper/                 LaTeX sources (NeurIPS 2025 style); main.tex, sections/, figures/, tables/, refs.bib
measure/               latency measurement (splitlib.py) and the pipelined prototype (measure_layers.py)
src/edgeopt/
  problem.py           instance = latency tables, payload, chunk counts, weights, uplink budget, cloud cap
  core.py              objective / constraints / barrier with analytic derivatives; Newton and barrier solvers
  first_order.py       GD, GD+backtracking, GD+Barzilai-Borwein, heavy ball, SGD-momentum, Nesterov,
                       Adagrad, RMSProp, Adam on the barrier-smoothed problem (option `precond="bandwidth"`:
                       plain GD taken in bandwidth-share coordinates, used as a comparison)
  decomposition.py     Lagrangian dual ascent, exact dual (Nelder-Mead), ADMM with capped-simplex projection
  integer.py           round-and-refine, Lagrangian table and bounds, exact search, alternating scheme
  closedform.py        closed-form uplink allocation (Proposition 2) and per-epoch cost (batched)
  online.py            static / myopic / hysteresis / look-ahead policies and the offline dynamic programme
  data.py              loaders for the 5G throughput traces and the Azure prompt-length traces
  figstyle.py          publication figure style (sizes, palette, helpers) shared by the figure scripts
experiments/
  run_all.py           e2 structure, e4 algorithms, e5 integer layer, e6 workload decisions, e7 online
  make_figures.py      Figures 1-5 of the report (fig1, fig2 here; fig3, fig5, fig6 in figures_more.py)
                       ->  paper/figures/*.pdf, at the 5.5 in text width of the NeurIPS style; labels in the
                       words of the report, text inside the figures 6.8-7.5 pt at print size
  make_tables.py       LaTeX tables read from results/*.json            ->  paper/tables/*.tex
                       (default: Table 1 of the report; `make_tables.py integer` and `make_tables.py online`
                       also write the optional tables of the integer and online experiments, whose numbers the
                       report states in Sec. 6.5 and in Figure 5)
  report_numbers.py    prints the key numbers quoted in the text, read from results/*.json
  common.py            measured-profile instances, real-data sampling, JSON helpers
tests/                 four test suites (see below)
data/                  downloaded public data, read by every experiment of step 3 (see "Data")
results/               experiment outputs (*.json), written by experiments/run_all.py
```

## Setup

Python 3.13 with `numpy`, `scipy`, `pandas`, `matplotlib` (see `requirements.txt`). `torch` and `transformers`
are needed only for the latency measurement. The measurement loads `Qwen/Qwen2.5-1.5B-Instruct` from a local
Hugging Face cache (set `HF_HOME` to it), the edge is the CPU with 4 threads and the cloud the CUDA GPU.

```bash
pip install -r requirements.txt
```

Every script is run with `python -I` (isolated mode), so it does not depend on `PYTHONPATH`.

## Reproduce

```bash
# 0. public data, read by every experiment of step 3 (without them steps 1, 4 and 5 still run) -- see "Data"

# 1. tests: derivatives, solver vs. scipy, closed forms, duality, integer layer, online policies
python -I tests/test_core.py
python -I tests/test_methods.py
python -I tests/test_integer.py
python -I tests/test_online.py

# 2. latency measurement (CPU + GPU, about 15 minutes); writes results/latency_profiles.json
#    HF_HOME = a Hugging Face cache that holds Qwen/Qwen2.5-1.5B-Instruct (for example
#    `hf download Qwen/Qwen2.5-1.5B-Instruct`); the measurement reads it offline
export HF_HOME=/path/to/hf_cache HF_HUB_OFFLINE=1
python -I -u measure/measure_layers.py \
    --tokens 256 512 1024 --prefix 0 --reps 5 --warmup 2 --e2e-settings m256_P0 m1024_P0 \
    --pipeline-chunks 6 --pipeline-splits 0 2 4 7 14 28 --pipeline-links 5 20 --pipeline-reps 1
#    prototype with a cloud shared by 9 streams, and the fully local runs (CPU only)
python -I -u measure/measure_layers.py --stages pipeline \
    --tokens 256 --prefix 0 --cloud-share 9 --pipeline-chunks 6 --pipeline-splits 0 7 14 19 21 23 28 \
    --pipeline-links 20 --pipeline-reps 1 --out results/pipeline_cloud_contention.json
python -I -u measure/measure_layers.py --no-gpu --stages pipeline \
    --tokens 256 --prefix 0 --pipeline-chunks 6 --pipeline-splits 28 --pipeline-links 5 20 \
    --pipeline-reps 2 --out results/pipeline_local.json
#    (the fully local rows of the first run include an unnecessary upload; the report uses pipeline_local.json)
#    without a GPU and without the model, the same stages run as a smoke test on a tiny random model (about 30 s);
#    its output is not read by any experiment
python -I measure/measure_layers.py --tiny --no-gpu --out results/tiny_smoke.json

# 3. experiments (e4 about 15 minutes on one core, the others a few minutes)
python -I experiments/run_all.py e2 e5 e6 e7
python -I experiments/run_all.py e4

# 4. figures and tables, then the paper
python -I experiments/make_figures.py
python -I experiments/make_tables.py
cd paper && latexmk -pdf main.tex        # -> paper/main.pdf (10 pages)

# 5. (check) the numbers quoted in the text
python -I experiments/report_numbers.py
```

The report's LaTeX sources are in `paper/` (`main.tex`, one file per section in `paper/sections/`, vector
figures in `paper/figures/`, references in `paper/refs.bib`); `main.tex` also holds the author block with the
footnote of page 1. The compiled report is `paper/main.pdf`.

Without the GPU the whole pipeline except step 2 runs on a laptop CPU: the experiment scripts read the
included `results/latency_profiles.json`, which holds the measured profiles used in the report.

## Data

* **UCC 5G production-network dataset** (Raca et al., MMSys 2020), file-download sessions:
  <https://github.com/uccmisl/5Gdataset> (`5G-production-dataset.zip`). Only the ``DL_bitrate`` column is
  used (one sample per second, in state ``D``), rescaled to a target mean rate.
* **Azure LLM inference traces** (released with Splitwise, ISCA 2024):
  <https://github.com/Azure/AzurePublicDataset>, files `data/AzureLLMInferenceTrace_conv.csv` and `_code.csv`
  (column `ContextTokens`).

```bash
mkdir -p data/ucc_5g data/azure_llm_trace
curl -L -o data/ucc_5g/5G-production-dataset.zip https://raw.githubusercontent.com/uccmisl/5Gdataset/master/5G-production-dataset.zip
unzip -o data/ucc_5g/5G-production-dataset.zip -d data/ucc_5g -x "__MACOSX/*"
curl -L -o data/azure_llm_trace/AzureLLMInferenceTrace_conv.csv https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv
curl -L -o data/azure_llm_trace/AzureLLMInferenceTrace_code.csv https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_code.csv
```

The raw data are not redistributed here; they belong to their authors.

`data/neurips2025_styles/` is where the official NeurIPS 2025 author kit (zip) is unpacked; `paper/neurips_2025.sty`
is the copy the report is built with.

## Hyperparameters and runtimes

| Component | Setting |
|---|---|
| Barrier method | `mu = 20`, `t0 = m / F(x0)`, Armijo constant 1e-4, step halving, Newton tolerance 1e-11 relative to `1 + t*F`, stop when `m/t <= 1e-10*F`; Newton system equilibrated (symmetric diagonal scaling) before factorisation |
| First-order methods | smoothed problem = first barrier stage with gap bound <= 1e-2 ("moderate") or 1e-4 ("strong") times `F`; common strictly feasible start; 4000 iterations; fraction-to-the-boundary factor 0.95 |
| step-size grids | GD {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}; SGD-momentum, Nesterov {1e-4, 3e-4, 1e-3, 3e-3}; heavy ball {3e-4, 1e-3, 3e-3, 1e-2} (momentum 0.9); Adagrad {0.1, 0.3, 1, 3}; RMSProp {3e-3, 1e-2, 3e-2, 0.1}, decay 0.999; Adam {3e-3, 1e-2, 3e-2, 0.1}, beta1 0.9, beta2 0.999 |
| line searches | backtracking starts from twice the previous accepted step; Barzilai-Borwein variant starts from the BB step clipped to a factor 1e3 around it; at most 60 halvings |
| noise study | log-normal noise, sigma 0.3, on every layer time at every gradient evaluation; best of the two best step sizes of the deterministic grid, three seeds, fixed-split setting only |
| dual ascent | step = 0.05 / 0.1 / 0.2 x (Newton step on the dual from a secant curvature estimate), 400 iterations, reported for the best scale |
| ADMM | penalty = 0.1 / 0.3 / 1 / 3 x median curvature of `F` in the shares, 4000 iterations, 8 warm-started Newton steps per device update, reported for the best scale |
| inner solves | certified error 1e-7 relative to the device objective (barrier error `m/t` plus the Newton decrement term); cold start = continuation in `t` (at most 100x per stage) until every device meets it, warm start = 12 Newton iterations at the final weight |
| integer layer | round-and-refine stops after 8 consecutive non-improving candidates; Lagrangian bound maximised with Nelder-Mead (at most 300 evaluations); exact search stops when the bound passes the incumbent |
| online | hysteresis theta in {0.5, 2}; look-ahead horizon 8 with an AR(1) forecast of the log-capacity (coefficient = lag-1 autocorrelation of the trace, level = mean of the first 100 epochs); static policy = minimiser of the average cost over the first 100 epochs; kappa in {0.02, 0.1, 0.5} s per layer |

Runtimes on one CPU core: tests about 2 minutes; `e2` 15 s, `e5` 2 min, `e6` 3 min, `e7` 8 min, `e4` about 15 min;
figures and tables under 1 min; the measurement about 15 min (CPU + GPU).

## What the code does

**Latency model** (`measure/splitlib.py`). `run_layers` executes the model's own decoder layers on a chosen
device, so a split forward pass equals the standard forward pass; `identity_check` verifies this (same arg-max,
differences at bf16 resolution) before anything is timed. `pipeline_run` runs the edge stage in one thread and
the link + cloud stage in another with a queue of depth one.

**Continuous problem** (`core.py`). Coordinates per device are `sigma = s/S`, `omega = u/U` (transmission time
`u = D/b` of one chunk, `U = 1` s) and `pi = p/U`, so the objective is linear and every gradient component is a time
(plain first-order methods need this; Newton's method does not care). A single-chunk request has no period variable:
its latency is `E + C + u` and its cloud share `C / (E + C + u)`. The implied bound `beta <= 1 - (N - 1) beta_min`
(budget plus minimum share) is kept as a local constraint of the primal solvers (`implied_cap=True`): it changes
nothing in the primal problem and tightens the dual side. The Lagrangian table drops it (`implied_cap=False`),
because there the other devices may run locally and upload nothing. All constraints are `g >= 0`; `eval` returns the objective, every slack, and their analytic
first and second derivatives. The barrier method starts where barrier and objective have comparable size, multiplies `t`
by 20 per outer iteration, and stops when the certified gap `m/t` is below `1e-10` of the objective. It raises
instead of returning when the last Newton solve did not converge (the `m/t` bound is valid only on the central
path). `Core.convex` says whether the continuous problem is convex: it is, without a cloud cap or with fixed
split points; the dual and ADMM solvers refuse the non-convex combination.

**Convexity note.** `C(s)/p` is *not* jointly convex in `(s, p)` (its Hessian block has negative determinant), so
with a cloud cap the split points are kept integer and convex machinery is used only for fixed split points,
for the relaxation used to round when the cap is absent, and for Lagrangian bounds (valid without convexity).

**Integer layer** (`integer.py`). `Lagrangian` builds the table `Lam[i, s]` of each device's Lagrangian cost at
every split point (a batch of tiny convex problems) and turns it into a lower bound for any prices;
`best_bound` maximises the bound over the prices. The bound is certified: every inner solve returns an upper bound on
its own error (`newton_local(...)[2]["err"]`), which `Lagrangian.bound` and `dual_function` subtract, so a reported
bound never exceeds the true optimum (up to the quadratic estimate of the Newton decrement). `round_and_refine` starts from the best of the rounded
relaxation and the two corners and moves one device at a time, ranking candidates by the table.
`exhaustive` visits split vectors in increasing lower-bound order and stops when the bound passes the incumbent.

**Online** (`online.py`). Per-epoch latency uses the closed-form allocation (bisection on the uplink price);
the offline optimum is a dynamic programme over all split vectors with transition cost `kappa * L1 distance`.

## Tests

| file | what is checked |
|---|---|
| `test_core.py` | analytic gradients/Hessians of objective and barrier vs. finite differences (observed 5e-10 rel., asserted 1e-5); barrier solver vs. SciPy `trust-constr` (observed 2e-7 rel., asserted 1e-6; certified gap below 1e-8); fixed-split solution vs. closed-form allocation (observed 3e-12); Proposition 1 vs. enumeration (0 mismatches in 125 configurations) |
| `test_methods.py` | strong duality (exact dual vs. barrier, and the dual value is a valid lower bound); dual ascent converges; ADMM converges; first-order iterates feasible and never below the minimum of the smoothed problem; non-convex case rejected |
| `test_integer.py` | exact search reproduces its own optimum, Lagrangian bound ≤ optimum (gap ≤ 1e-6), heuristics ≥ optimum |
| `test_online.py` | closed-form allocation vs. barrier; batched epoch cost; offline DP = brute force; every policy ≥ offline optimum; myopic with zero switching cost = offline optimum |

## Notes for reuse

* Keep the barrier parameter moderate where first-order methods are compared: the conditioning of `t F + phi`
  grows with `t` (Figure 3).
* Inner Newton solves of the decomposition methods use a diagonal equilibration of the 3x3 systems. Their
  accuracy is certified (`err`), and dual values / Lagrangian bounds subtract it; with a bare barrier value
  (no error subtracted) the "bound" sits above the optimum by a few 1e-5 per device.
* Take the transmission time `u = D/b` (not the share `b/B`) as the coordinate of first-order methods: the
  gradient components then have the same units (e4 reports plain GD in both coordinate systems).
* "Distance to the optimum" always means `|F - F*| / F*` with `F*` the optimum of the problem that is solved. This is
  the measure in Table 1, in Figure 3(a), (b), (d) and in the step-size numbers of the text (Figure 3(c) plots
  `final_rel_F` of the step-size grid). The gap of the smoothed objective (`final_rel_Phi`) is also stored and
  printed by `report_numbers.py`; it differs slightly because the minimiser of `t F + phi` is not the minimiser of `F`.
* `python -I` is assumed everywhere; scripts add their own directories to `sys.path`.

## Names in the report and in the code

| report | code |
|---|---|
| split point, layers computed on the device | `s`, `s_i` (0 = offload everything, `L` = whole model on the device) |
| bandwidth share, share of the upload link | `b`, `b / B` (beta); transmission / upload time `u = D / b` |
| cloud limit | cloud cap `rho` of the instance (`problem.py`) |
| period | `p` (`P_i`), the slower of the two stages |
| interior-point method, Newton's method | `barrier_method`, `newton_full` (`core.py`) |
| dual ascent, ADMM | `dual_ascent`, `admm` (`decomposition.py`) |
| local search | `round_and_refine` (`integer.py`) |
| exact search | `exhaustive` with Lagrangian bound pruning (`integer.py`) |
| alternating scheme | `alternate` (`integer.py`) |
| online rule "never change" | policy `static` (`online.py`) |
| online rule "re-optimise every second" | policy `myopic` (`online.py`) |
| hysteresis rule, threshold theta | policy `hysteresis` (`theta`), look 8 s ahead: policy `lookahead` (`H = 8`) |
| best possible sequence | `offline_optimum`, the dynamic programme (`online.py`) |
| fixed rules: offload everything / half the layers on the device / whole model on the device / one common split point | `offload` / `half` / `local` / `common` (e6) |
| without pipelining | `sequential` (e6: the joint decision executed chunk by chunk) |

