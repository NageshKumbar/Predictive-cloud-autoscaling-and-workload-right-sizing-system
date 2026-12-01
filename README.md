# Predictive Cloud Autoscaling & Workload Right-Sizing

A production-style control plane that replaces purely **reactive** Kubernetes autoscaling with
**forecast-driven** scaling, and cuts cloud spend by **safely consolidating underutilised nodes**.

* A **PatchTST** transformer forecasts requests/s, memory pressure and queue depth **5 and 10 minutes
  ahead**, as P50 and P90 quantiles.
* A **proactive autoscaler** turns the P90 forecast into a `minReplicas` floor on the workload's
  HorizontalPodAutoscaler, so pods are warm *before* traffic arrives. A 45-second container cold start
  stops causing dropped requests.
* A **First-Fit-Decreasing bin-packing consolidator** finds nodes below 30% CPU and memory over 15
  minutes. It proves their pods fit elsewhere under a 75% ceiling and that every PodDisruptionBudget
  holds, then cordons and drains them.
* A **digital twin** runs the classic reactive HPA and the predictive scaler side by side on the same
  traffic, so you can see the benefit with no cluster (`DRY_RUN=true`). The same code drives a real
  cluster with `DRY_RUN=false`.
* A **live dashboard** (dark mode, Tailwind + Chart.js, no build step) lets you inject a 5x flash
  crowd or an overnight trough and watch both autoscalers respond.

---

## Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [Architecture](#2-architecture)
3. [Repository layout](#3-repository-layout)
4. [Quick start (Docker)](#4-quick-start-docker)
5. [Local Python setup](#5-local-python-setup)
6. [Using the dashboard](#6-using-the-dashboard)
7. [How each component works](#7-how-each-component-works)
   1. [Telemetry simulator](#71-telemetry-simulator-data_pipelinesimulatorpy)
   2. [Cross-module contracts](#72-cross-module-contracts-commoncontractspy)
   3. [PatchTST model](#73-patchtst-model-ml_enginemodelpy)
   4. [Training pipeline](#74-training-pipeline-ml_enginetrainpy)
   5. [Inference service](#75-inference-service-ml_engineinferencepy)
   6. [Proactive autoscaler](#76-proactive-autoscaler-control_planescalerpy)
   7. [Reactive HPA digital twin](#77-reactive-hpa-digital-twin-control_planescalerpy)
   8. [Simulation step lifecycle](#78-simulation-step-lifecycle-control_planeenginepy)
   9. [Bin-packing consolidator](#79-bin-packing-consolidator-control_planeconsolidatorpy)
   10. [KPI definitions](#710-kpi-definitions)
   11. [Live mode control loop](#711-live-mode-control-loop-control_planelivepy)
8. [REST API reference](#8-rest-api-reference)
9. [Prometheus metrics](#9-prometheus-metrics)
10. [Configuration reference](#10-configuration-reference)
11. [Deploying to a real Kubernetes cluster](#11-deploying-to-a-real-kubernetes-cluster)
12. [Testing](#12-testing)
13. [Design decisions, extensions & limitations](#13-design-decisions-extensions--limitations)
14. [Troubleshooting](#14-troubleshooting)

---

## 1. Results at a glance

Numbers measured on this repository with the default seeds (CPU-only laptop, Python 3.15, PyTorch 2.15):

| What | Result |
|---|---|
| Training data | 14 days × 1,440 min = **20,160** rows, 80/20 chronological split |
| PatchTST size | **1.22 M** parameters (input `(B, 60, 7)` → output `(B, 2, 3, 2)`) |
| Training run | 25 epochs (best epoch 22), 16,059 train / 4,027 validation windows, ≈ 29 min on a laptop CPU |
| Validation RPS (P50) | MAE **25.7 rps**, RMSE **104.4 rps**, MAPE **8.4%** (t+5: MAE 21.9 · t+10: MAE 29.5) |
| Validation P90 coverage | rps **89.7%**, memory 89.1%, queue 87.8% (target 90%: well calibrated) |
| Memory pressure forecast | MAE **1.1 pts** (t+5) / 1.5 pts (t+10) |
| Inference latency | median **2.7 ms**, max 8.4 ms per forecast on CPU (budget < 50 ms) |
| Injected 5x flash surge (4 h run) | reactive HPA dropped **5,823** requests, proactive **2,996**: **49% fewer** (2,826 prevented). In the surge's first minute the P90 forecast jumped to 839 rps and `minReplicas` went 4 → 37. Every remaining proactive drop falls in the first two minutes, before any pod can finish its 45 s cold start |
| Node consolidation | 6 nodes drained (the idle `g5.xlarge` + spare `c6i.xlarge`): $4.378/hr → $2.862/hr, **34.6% lower** now, **32.5%** cumulative over the run |
| Price of the headroom | the proactive arm used 39% more pod-minutes than the reactive HPA. The P90 floor buys capacity before it is needed, and node consolidation more than pays for it |

> Your numbers will vary slightly with CPU, PyTorch build and random seeds.

**Known model weakness:** the forecast reacts fast to a surge's *onset*, but during the
*plateau* of an extreme 5x surge its P90 under-shoots actual traffic (e.g. ≈ 400–600 rps forecast
against ≈ 750–870 rps actual). Flash crowds are only ~5% of the training data. The design tolerates
this: the stock HPA keeps scaling above the predictive floor, and the 300 s cooldown stops the floor
from collapsing mid-surge, so no requests were dropped in that phase.

---

## 2. Architecture

```mermaid
flowchart LR
    subgraph data_pipeline
        SIM[TelemetrySimulator<br/>rps · memory · queue · calendar]
        CSV[(historical_telemetry.csv<br/>20,160 rows)]
    end
    subgraph ml_engine
        TRAIN[train.py<br/>AdamW + cosine LR<br/>early stopping]
        CKPT[(patchtst_forecaster.pt<br/>weights + scaler stats)]
        INF[TrafficForecaster<br/>predict → P50/P90 @ t+5, t+10]
    end
    subgraph control_plane
        API[FastAPI main.py]
        ENG[SimulationEngine<br/>digital twin]
        PRO[ProactiveAutoscaler<br/>P90 up · P50 down · 300 s cooldown]
        HPA[HPATwin ×2<br/>reactive vs proactive]
        CON[BinPackingConsolidator<br/>FFD · PDB · 75% ceiling]
        ACT[KubernetesActuator<br/>patch HPA minReplicas]
        LIVE[LiveController<br/>DRY_RUN=false]
    end
    DASH[dashboard/index.html]
    PROM[(Prometheus)]
    K8S[(Kubernetes API)]

    SIM --> CSV --> TRAIN --> CKPT --> INF
    SIM --> ENG
    ENG --> INF
    ENG --> PRO --> HPA
    ENG --> CON
    API --> ENG
    DASH <--> API
    PROM -- scrape /metrics --> API
    LIVE -- query_range --> PROM
    LIVE --> INF
    LIVE --> PRO --> ACT --> K8S
    LIVE --> CON -- cordon + evict --> K8S
```

Two execution modes share every algorithm:

| | `DRY_RUN=true` (default) | `DRY_RUN=false` |
|---|---|---|
| Telemetry | built-in simulator, one simulated minute per step | Prometheus `query_range` (last 60 min, 1 min step) |
| Scaling | proactive & reactive HPA twins with 45 s cold starts | `PATCH spec.minReplicas` on the real HPA |
| Consolidation | simulated EKS-like cluster (11 nodes, PDBs, GPU) | real nodes / pods / PDBs / metrics-server, cordon + Eviction API |
| Driven by | dashboard / `POST /simulation/step` | background loop every 60 s (the twin is still available) |

---

## 3. Repository layout

```
predictive-autoscaler/
├── requirements.txt            pinned runtime dependencies
├── requirements-dev.txt        + pytest
├── Dockerfile                  python:3.13-slim, CPU-only torch, non-root, healthcheck
├── docker-compose.yml          control-plane (:8000) + prometheus (:9090)
├── prometheus.yml              scrape config for the control plane
├── README.md                   this file
├── common/
│   ├── __init__.py
│   └── contracts.py            ★ shared contracts: feature order, targets, horizons, quantiles,
│                                 tensor shapes, metric names, artifact paths, calendar encodings
├── data_pipeline/
│   ├── __init__.py
│   └── simulator.py            telemetry generator (offline CSV + live stream + Prometheus gauges)
├── ml_engine/
│   ├── __init__.py
│   ├── features.py             log1p + StandardScaler transform shared by train & inference
│   ├── model.py                PatchTST (RevIN, patching, encoder, quantile head) + loss
│   ├── train.py                training pipeline & CLI
│   ├── inference.py            TrafficForecaster (checkpoint loading, fallback, latency)
│   └── artifacts/              patchtst_forecaster.pt + training_report.json (generated)
├── control_plane/
│   ├── __init__.py
│   ├── config.py               environment-driven settings
│   ├── schemas.py              strict Pydantic v2 API contracts
│   ├── scaler.py               ProactiveAutoscaler, PodPool, HPATwin, KubernetesActuator
│   ├── consolidator.py         FFD consolidator, simulated cluster, live cluster adapter
│   ├── engine.py               digital-twin simulation engine (one step = one minute)
│   ├── live.py                 DRY_RUN=false control loop + Prometheus telemetry source
│   ├── training.py             background retraining with model hot-reload
│   ├── metrics.py              Prometheus collectors of the control plane
│   ├── k8s.py                  lazy Kubernetes client bootstrap & quantity parsing
│   └── main.py                 FastAPI application
├── k8s_manifests/
│   ├── rbac.yaml               Namespace, ServiceAccount, least-privilege ClusterRole + binding
│   ├── deployment.yaml         ConfigMap, control-plane Deployment (probes), Service
│   ├── hpa.yaml                target workload HPA (autoscaling/v2) + PodDisruptionBudget
│   └── target-workload.yaml    example "web-api" Deployment + Service to scale
├── dashboard/
│   └── index.html              self-contained observability dashboard
└── tests/                      pytest suite (model, simulator, scaler, consolidator, API)
```

Compared with the original specification, three things changed:

* `common/contracts.py` was added. It is the single source of truth that keeps the four packages in
  step, so feature order, metric names and tensor shapes are defined once and never duplicated.
* `ml_engine/features.py`, `control_plane/{config,engine,live,training,metrics,k8s}.py`,
  `k8s_manifests/target-workload.yaml` and `tests/` were split out of what would otherwise have been
  very large files.
* Everything the specification asked for is still at the path it asked for.

---

## 4. Quick start (Docker)

Prerequisites: Docker with Compose v2.

```bash
docker-compose up --build        # or: docker compose up --build
```

| URL | What |
|---|---|
| http://localhost:8000 | live dashboard |
| http://localhost:8000/docs | interactive OpenAPI docs |
| http://localhost:8000/metrics | Prometheus exposition |
| http://localhost:9090 | Prometheus UI (try `autoscaler_ready_pods` or `sim_requests_per_second`) |

On first boot no trained checkpoint exists, so the API serves forecasts from a statistical fallback.
The dashboard shows a yellow "heuristic fallback" badge. Because `AUTO_TRAIN_ON_STARTUP=true`, a
25-epoch training run also starts in the background. It takes roughly 15–30 minutes on a laptop CPU,
depending on cores. You can use the dashboard meanwhile. When it finishes, the model is **hot-reloaded** with no restart and the badge turns green ("PatchTST").
Weights persist in the `model-artifacts` Docker volume.

To bake trained weights into the image instead:

```bash
docker build --build-arg PRETRAIN=true -t predictive-autoscaler:latest .
```

---

## 5. Local Python setup

Python 3.12–3.15 are supported. The pinned versions have wheels for each of them.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

# 1) generate the 14-day dataset (optional: training does it automatically if missing)
python -m data_pipeline.simulator generate --days 14

# 2) train PatchTST (25 epochs, early stopping) -> ml_engine/artifacts/patchtst_forecaster.pt
#    ~15-30 min on a laptop CPU; use --epochs 5 for a quick (less accurate) model
python -m ml_engine.train
#    options: --epochs 10  --batch-size 256  --lr 1e-3  --patience 6  --regenerate  --threads 4

# 3) run the control plane + dashboard
uvicorn control_plane.main:app --host 0.0.0.0 --port 8000
#    then open http://localhost:8000

# 4) run the tests
pytest -q
```

Run the simulator on its own as a Prometheus target (one simulated minute per real second):

```bash
python -m data_pipeline.simulator stream --port 9100 --interval 1.0
curl localhost:9100/metrics | grep sim_
```

> **Windows note:** PyTorch wheels contain very long file paths. If `pip install torch` fails with
> `OSError: [Errno 2] No such file or directory` inside `site-packages`, create the virtual
> environment at a short path (for example `C:\venvs\pa`) or enable Win32 long paths.

---

## 6. Using the dashboard

| Control | Effect |
|---|---|
| **▶ Play / ❚❚ Pause** | advance the twin continuously at the selected speed (1 simulated minute per 1 s / 0.4 s / 0.15 s) |
| **+1 / +10 / +60 min** | advance by a fixed number of simulated minutes |
| **⚡ Inject 5x Flash Spike** | starts a 5x surge immediately (5 min ramp, 15 min hold, 10 min decay) and starts playback |
| **🌙 Simulate Overnight Trough** | traffic falls 80% (5 min ramp, 45 min hold, 15 min recovery) |
| **↺ Reset Simulation** | rebuilds the simulator, both autoscalers and the cluster |
| **Train model** | `POST /model/train`; progress is shown inline and the model hot-reloads when done |

What you see:

* **KPI cards**
  * *Cold-Start Dropped Requests Prevented*: reactive drops minus proactive drops.
  * *Cloud Cost Savings %*: cumulative node cost against the baseline fleet.
  * *Inference Latency*: with a check against the 50 ms budget.
  * *Active Nodes Consolidated*: nodes drained so far.
* **Decision panel**: the latest proactive decision, with the P50/P90 forecast, the `minReplicas` it
  set, and the time left on the scale-down cooldown.
* **Actual RPS vs. Predicted P90 RPS**: the orange line plots, for each minute, the P90 the model
  forecast *five minutes earlier* for that minute. The gap between the lines is the forecast error
  you would have had to act on. The dashed line is the proactive arm's ready capacity (pods × 50 rps).
* **Reactive vs. Proactive Ready Pods** (step chart): the dashed line is the pods actually needed
  (`ceil(rps / 50)`). Whenever a line sits below the dashed line, that arm is dropping requests.
* **Node Bin-Packing & Consolidation table**: each node's 15-minute CPU and memory (bar turns red at
  the 75% ceiling), requests, pods, $/hr and its plan action (`Cordon & drain`, `Blocked` with the
  exact reason, `Receives pods`, `Keep`, `Terminated`).
* **Pending pod moves** and the **control-plane event log**.

A good demo:

1. Press **+60 min** twice. Traffic climbs through the morning, and after about 10 minutes the
   consolidator has drained the idle GPU node and a few spare CPU nodes.
2. Press **⚡ Inject 5x Flash Spike**. Watch the proactive arm raise `minReplicas` while the surge is
   still ramping. The reactive HPA waits for CPU to rise, then for its pods to boot, so it falls below
   the dashed "needed" line and drops requests.
3. Press **🌙 Simulate Overnight Trough**. The proactive arm holds capacity for 300 s, then steps down
   on the P50 forecast at most 50% at a time. Nodes become underutilised and get consolidated again.

---

## 7. How each component works

### 7.1 Telemetry simulator (`data_pipeline/simulator.py`)

`TelemetrySimulator.next_point(current_capacity)` produces one 1-minute sample, then advances the
clock. Both the offline dataset and the live stream call the same function, so live traffic comes
from the same distribution the model was trained on.

| Signal | Model |
|---|---|
| `rps` | `trough + (peak − trough) · (½(1 + cos(2π(h − 14)/24)))^1.5` peaking at 14:00. Trough = **20% of peak (80% overnight drop)**; weekday peak 420 rps; weekends × 0.72; a 2nd harmonic adds a lunch/evening shoulder; AR(1) multiplicative noise (3.5%) plus white noise. **Flash crowds** arrive randomly (2/day in the dataset) with a **4x–6x** multiplier, a 3–8 min raised-cosine ramp, an 8–25 min hold and an exponential decay. |
| `memory_pressure_pct` | `28 + 30·(1 − e^(−1.2·load))` (saturating, correlated with RPS), plus a **sawtooth leak** that climbs ≈0.02–0.06 %/min until a random GC threshold (6–14%) knocks it back to 10%, plus up to +8% under request backlog, plus noise. Clipped to [3, 99]. |
| `queue_depth` | Backlog dynamics against `current_capacity` (req/s). When `rps > capacity`, the queue grows by `excess·60·(1 + 0.5·excess/capacity)`, which is **super-linear** because retries amplify overload. Otherwise it drains at 80% of the spare capacity. Poisson jitter `∝ utilisation⁴` is added and the queue is capped at 250k. |
| `hour_sin, hour_cos, dow_sin, dow_cos` | cyclical calendar encodings (`common.contracts.temporal_encodings`) |

If no capacity is passed (offline dataset mode), the simulator uses an internal "legacy reactive"
capacity model. It provisions for the RPS of 3 minutes ago × 1.2 and grows at most ~2x per minute,
which produces realistic backlogs during flash crowds. In the control plane, capacity is the
proactive arm's real ready capacity.

`inject_event("flash_surge" | "overnight_drop", magnitude, duration)` starts an event **now**. Its
first minute already moves traffic. Prometheus gauges: `sim_requests_per_second`,
`sim_memory_pressure_pct`, `sim_queue_depth`, plus `sim_capacity_rps` and
`sim_traffic_event_active{kind}`.

### 7.2 Cross-module contracts (`common/contracts.py`)

| Contract | Value |
|---|---|
| Feature order (tensor last axis) | `rps, memory_pressure_pct, queue_depth, hour_sin, hour_cos, dow_sin, dow_cos` |
| Model input | `(batch_size, seq_len=60, num_features=7)` |
| Model output | `(batch_size, 2 horizons [t+5, t+10], 3 targets [rps, memory, queue], 2 quantiles [P50, P90])` |
| Pod capacity | 50 rps per ready pod; 45 s cold start |
| Forecast JSON | `{"t_plus_5": {"rps": {"p50", "p90"}, "memory_pressure_pct": {...}, "queue_depth": {...}}, "t_plus_10": {...}, "inference_latency_ms", "model_source", "model_trained_at"}` |

The checkpoint stores its feature and target column lists. `TrafficForecaster` refuses a checkpoint
whose contract differs and falls back instead of silently producing wrong forecasts.

### 7.3 PatchTST model (`ml_engine/model.py`)

```
x (B, 60, 7) ── RevIN normalise (per sample, per channel; learnable positive affine)
             ── channel-independent patching: end-pad 6 → unfold(len=12, stride=6) → 10 patches/channel
             ── Linear(12 → d_model=64) + learnable positional encoding (1, 10, 64) + dropout
             ── TransformerEncoder ×2 (4 heads, d_ff=128, dropout 0.1, GELU, pre-norm), shared by all channels
             ── LayerNorm → reshape (B, 7·10·64 = 4480)
             ── head: Dropout → Linear(4480 → 256) → GELU → Dropout → Linear(256 → 2·3·2)
             ── monotone quantiles: P50 = loc,  P90 = P50 + softplus(Δ)   (P90 ≥ P50 by construction)
             ── RevIN de-normalise the 3 target channels → y (B, 2, 3, 2)
```

* **Patching** turns 60 time steps into 10 tokens per channel. Attention then works on local motifs
  (12-minute shapes) instead of single noisy points, with a 6× shorter sequence.
* **Channel independence** (PatchTST's key idea) means one encoder is shared across all 7 channels.
  The **cross-channel flatten head** then lets the RPS forecast use queue, memory and calendar context.
* **RevIN** removes level shifts between windows, which matters because the night trough and the
  afternoon peak differ by 5x. A minimum std floor of 0.25 standardised units stops a flat window
  (for example an empty queue) from blowing up a later spike. The affine scale is `exp(log_γ)`, so it
  is always positive and quantile order survives de-normalisation.
* **Loss** = mean pinball loss over q ∈ {0.5, 0.9} + 0.5 × Huber(P50). Pinball loss
  `max(q·e, (q−1)·e)` is minimised exactly at the q-th conditional quantile. The Huber term
  stabilises early training.

### 7.4 Training pipeline (`ml_engine/train.py`)

1. `load_or_generate_historical` reads `data_pipeline/historical_telemetry.csv`, or generates 14 days
   if the file is missing.
2. **Chronological 80/20 split.** A training window must have *all* its targets inside the first 80%
   of rows. Validation windows have every target in the held-out tail. Their inputs may look back
   across the boundary, which is legitimate because that history is known at forecast time.
3. `FeatureScaler` applies `log1p(queue_depth)`, then a `StandardScaler` **fitted on training rows
   only**. Quantiles are invariant under monotonic transforms, so the P90 learned in log space is
   still the P90 after `expm1`.
4. `SlidingWindowDataset` maps window i to `x = rows[i : i+60]` and `y = rows[i+59+{5,10}, targets]`.
5. AdamW (lr 1e-3, weight decay 1e-4), `CosineAnnealingLR` over the epoch budget (25), gradient
   clipping at 1.0, **early stopping** (patience 6) on validation loss, keeping the best weights.
6. Every epoch logs train/validation loss, validation **MAE**, **RMSE** and **P90 coverage %** for RPS,
   in original units. The final report adds per-target and per-horizon metrics and MAPE.
7. The checkpoint (weights, model config, scaler mean/scale, contracts, validation metrics) is written
   **atomically** to `ml_engine/artifacts/patchtst_forecaster.pt`. A hot-reloading API therefore never
   reads a half-written file. The full report goes to `training_report.json`.

A well-calibrated model shows **P90 coverage near 90%**: actual values exceed the P90 about 10% of the
time. Much lower means the scale-up signal is too optimistic. Much higher means you are paying for
idle pods.

### 7.5 Inference service (`ml_engine/inference.py`)

`TrafficForecaster` loads the checkpoint at startup with `torch.load(weights_only=True)`, so no
arbitrary pickle code runs. It warms the model up and serves `predict(window: list[dict]) -> dict`:

* windows shorter than 60 points are left-padded, longer ones are truncated to the last 60;
* missing calendar encodings are derived from `timestamp`;
* outputs are inverse-transformed, non-negative, memory is clipped to 0–100%, and P90 ≥ P50;
* the result includes `inference_latency_ms`, typically 2–5 ms on CPU against a < 50 ms budget.

**Warm-up.** Every load runs the full predict path once, so the first real request pays no one-time
costs such as torch kernel selection or lazy numpy imports.

**Automatic fallback.** If the checkpoint is missing, corrupt or incompatible, a PatchTST is still
initialised and warmed up, so tensor shapes are validated at boot. Forecasts then come from a damped
linear-trend extrapolation with residual-scaled P90 bands, and `model_source` reports
`"heuristic_fallback"`. The API never crashes on first boot. `load()` can be called at any time; the
training manager uses it to hot-swap new weights.

### 7.6 Proactive autoscaler (`control_plane/scaler.py`)

The scaler runs once per minute with a fresh forecast:

```
p90_rps   = max(P90_rps[t+5], P90_rps[t+10])
lead_rps  = P90 path interpolated at t + warm-up (45 s) + decision interval (60 s)
queue_pods= ceil(P90_queue / (50 rps × 60 s))         (0 if the queue is below 50, which is noise)
up_target = clamp(ceil(max(p90_rps, lead_rps, current_rps) / 50) + queue_pods, 2, 50)
p50_target= clamp(ceil(max(P50_rps, current_rps) / 50) + queue_pods(P50_queue), 2, 50)
```

Decision rules (anti-flapping guardrails):

| Rule | Purpose |
|---|---|
| **Scale UP immediately** when `up_target > current` (P90 = aggressive) | pods start their 45 s warm-up 5–10 minutes before the surge arrives |
| **Scale DOWN only if** the P50 requirement, stabilised as the max over 300 s, is below current (P50 = conservative) | release capacity only when typical demand clearly needs fewer pods |
| Never scale below the **highest P90 requirement in the last 300 s** | otherwise the next noisy tick scales straight back up |
| **300 s cooldown** after any change before a scale-down; no scale-down during the first 300 s of observation | stabilisation window |
| At most **−50% per scale-down**; clamp to **[2, 50]** | blast-radius limits |

The output is a `ScalingDecision` (action, current/desired replicas, P50/P90, queue pods, cooldown
remaining, a human-readable reason). It becomes the HPA's **`minReplicas`**: the proactive scaler sets
a floor, and the standard HPA still scales above it on CPU. This "predictive floor + reactive safety
net" design is what makes it safe to roll out.

**`KubernetesActuator`.** With `DRY_RUN=true` it only records the intent. With `DRY_RUN=false` it
reads the HPA, clamps to its `maxReplicas`, skips no-op patches, and calls
`AutoscalingV2Api.patch_namespaced_horizontal_pod_autoscaler(name, ns, {"spec": {"minReplicas": n}})`.
Failures are logged and returned. They never stop the loop.

### 7.7 Reactive HPA digital twin (`control_plane/scaler.py`)

`HPATwin` re-implements the `autoscaling/v2` controller:

* a **15 s sync period**;
* CPU = `rps / (ready_pods × 50) × 100`, capped at 150% (CPU limit = 1.5× request), averaged over a
  **60 s metrics window** (metrics-server);
* `desired = ceil(ready × cpu / 80)` with the **10% tolerance**;
* the default **scale-up policy** `max(+100%, +4 pods)` per 15 s;
* **300 s scale-down stabilisation** (the max recommendation over the window);
* `minReplicas` / `maxReplicas`.

`PodPool` models the **45 s cold start**: new pods are *booting* until `now + 45 s`, and only *ready*
pods serve traffic. On scale-in, booting pods are deleted first.

Every 15 s tick accumulates:

* **dropped requests**: `max(0, rps − ready × 50) × 15 s`;
* **idle pod-minutes**: provisioned pods minus `ceil(rps / 50)`;
* **pod-minutes** (cost proxy);
* **SLA-violation minutes**: minutes with any drop.

Two instances run on identical traffic:

* **reactive**: `minReplicas = 2`, which is classic HPA;
* **proactive**: `minReplicas` is patched every minute by `ProactiveAutoscaler`, exactly as in live mode.

### 7.8 Simulation step lifecycle (`control_plane/engine.py`)

`POST /simulation/step` advances one simulated minute:

1. Generate the next minute of telemetry. Queue dynamics use the proactive arm's ready capacity.
2. Tick both HPA twins 4 times (every 15 s) with linearly interpolated RPS.
3. Forecast t+5 and t+10 from the last 60 minutes. Store the t+5 forecast so the chart can show it
   when that minute arrives.
4. `ProactiveAutoscaler.decide` patches the proactive arm's `minReplicas`.
5. Sync the simulated cluster: the web-api pod count follows the proactive arm. The scheduler uses
   LeastAllocated, and a node is provisioned (cluster-autoscaler style) when nothing fits. Record node
   utilisation.
6. Build an FFD consolidation plan that reserves room for the pods the P90 forecast will need. Every
   `CONSOLIDATION_INTERVAL_MINUTES` (10) the plan is executed automatically (`AUTO_CONSOLIDATE=true`).
7. Update KPIs, Prometheus gauges and chart history, then return the full `SimulationStepMetrics`.

The twin starts at Wednesday 05:00 (`SIM_START`) after a 120-minute warm-up, so the model always has
a full 60-minute window. One step takes ≈ 10–20 ms.

### 7.9 Bin-packing consolidator (`control_plane/consolidator.py`)

**Simulated cluster (`ClusterSimulator`).** Baseline fleet: 8 × `c6i.xlarge` (4 vCPU / 8 GiB,
**$0.17/hr**) and 3 × `g5.xlarge` (1 GPU / 16 GiB, **$1.006/hr**), totalling $4.378/hr. It runs:

* DaemonSets on every node: kube-proxy, node-exporter, fluent-bit;
* `checkout` ×3 (PDB minAvailable 2), `payments` ×2 (PDB minAvailable 1), `search-api` ×4 (PDB
  minAvailable 3);
* `redis-primary` (PDB maxUnavailable 0, so it is **never** drainable), `kafka-connect` ×2 (PDB
  maxUnavailable 1), `batch-worker` ×2, `notifications` ×2;
* `legacy-cron` (a bare pod with no controller, so it is **not evictable**);
* two GPU workloads, `ml-inference` (PDB) and `embedding-batch`;
* the autoscaled `web-api` (250m / 384Mi per pod; PDB maxUnavailable 25%).

GPU nodes are tainted, so only GPU pods run there.

**Algorithm (`BinPackingConsolidator.plan`).**

1. **Candidates**: active nodes with a full 15-minute history whose rolling **average CPU < 30% and
   memory < 30%**. They are ordered emptiest first, then most expensive first.
2. For each candidate, simulate the drain:
   * DaemonSet pods are ignored, because they go away with the node.
   * Any **non-evictable** pod (no controller, mirror pod, `emptyDir` local storage) blocks the drain.
   * **PodDisruptionBudgets**: evictions per PDB, accumulated across the whole plan, must stay within
     `disruptionsAllowed`. In a live cluster this comes from the PDB status. In the simulation it is
     computed from `minAvailable` / `maxUnavailable`.
   * **First-Fit Decreasing**: sort pods by size (GPU first, then normalised CPU + memory requests),
     largest first. Place each on the *first* remaining node, sorted fullest-first (tighter packing).
     A placement is valid only if requests fit allocatable, **and** the node stays **≤ 75%** CPU and
     memory by requests, **and** by 15-minute observed usage. GPU pods need a free GPU. CPU pods may
     not use GPU nodes.
   * If every pod fits, the drain is committed to the simulated state, so the next candidate sees
     the new load. Otherwise the node is reported as **blocked** with the exact reason.
3. **Forecast-aware headroom** (an extension). If the P90 forecast needs N more replicas of the
   autoscaled workload, N phantom pods must still fit after all drains. Drains are rolled back, last
   first, until they do. Consolidation never removes the capacity an imminent surge needs.
4. **Cost report**: nodes to cordon/drain, every pod move, blocked nodes, current versus projected
   $/hr, **hourly and annualised savings** (× 8,760 h) and **% reduction**.

In the default scenario, the idle `g5.xlarge` and the spare `c6i.xlarge` nodes are drained, about 32–35%
lower cost. Two candidate nodes stay blocked, each with its reason shown:

* the `embedding-batch` GPU node: "no node with a free GPU";
* the node hosting `legacy-cron`: a bare pod, so not evictable.

`redis-primary`'s PDB (`maxUnavailable: 0`) would block its node the same way if that node ever became
underutilised. Nodes provisioned during a surge are drained again once traffic subsides.

### 7.10 KPI definitions

| KPI | Definition |
|---|---|
| Cold-Start Dropped Requests Prevented | `reactive.dropped_total − proactive.dropped_total` (requests) |
| Cloud Cost Savings % (card) | `1 − Σ(actual cluster $/min) / Σ(baseline fleet $/min)` since reset |
| `node_cost_savings_pct` | the same comparison, but for the current minute only |
| `pod_minutes_saved_pct` | `1 − proactive pod-minutes / reactive pod-minutes`. It can be negative: the P90 floor deliberately buys some headroom |
| Inference Latency | last forecast's wall-clock latency (ms) |
| Active Nodes Consolidated | nodes drained and terminated since reset |
| SLA-violation minutes | minutes in which an arm dropped any request |
| Idle pod-minutes | provisioned pods beyond `ceil(rps / 50)`, integrated over time |

### 7.11 Live mode control loop (`control_plane/live.py`)

With `DRY_RUN=false` (and `LIVE_LOOP_ENABLED=true`), a background task runs every
`LIVE_LOOP_INTERVAL_SECONDS` (60 s):

1. `PrometheusTelemetrySource` runs three `query_range` calls (last 60 minutes, `step=60s`) over
   **httpx**, aligns them to minute buckets and forward-fills scrape gaps.
2. PatchTST forecasts.
3. Read the target HPA, run `ProactiveAutoscaler.decide` on the current `minReplicas`, and patch it if
   it changed.
4. `LiveClusterAdapter.snapshot()` builds the cluster model. It lists nodes (allocatable, GPU,
   instance type → price), running pods (requests, owners, evictability), PDBs (with
   `status.disruptionsAllowed`), and metrics-server usage when available (otherwise requests). It
   keeps its own 15-minute rolling history per node.
5. Plan, then, at most once per `CONSOLIDATION_INTERVAL_MINUTES` and only with
   `ENABLE_NODE_DRAIN=true`, **cordon** each node (`spec.unschedulable=true`) and **evict** its pods
   through the Eviction API. The API server enforces PDBs again server-side. Removing the empty nodes
   is left to your node autoscaler (Cluster Autoscaler / Karpenter).
6. Errors (Prometheus down, API forbidden, ...) are recorded in `GET /live/status`, `/health`
   reports `degraded`, and the loop keeps running.

---

## 8. REST API reference

Interactive docs: `http://localhost:8000/docs`. All request bodies are strict: unknown fields return
`422`.

| Method & path | Body / query | Returns |
|---|---|---|
| `GET /` | – | dashboard HTML |
| `GET /health` | – | `HealthResponse`: status, dry_run, model_source, simulation step, sim time, uptime |
| `GET /config` | – | effective configuration (scaling, consolidation, live loop) |
| `POST /forecast` | `{"window": [TelemetryPoint, ...]}` (1–1440 points) | `ForecastResponse` |
| `POST /simulation/step` | `?steps=1` (1–240) | `SimulationStepMetrics` (full state after the last step) |
| `POST /simulation/inject-spike` | `{"kind": "flash_surge" \| "overnight_drop", "magnitude"?: float, "duration_minutes"?: int}` | `SpikeResponse` |
| `POST /simulation/reset` | – | `SimulationStepMetrics` at step 0 |
| `GET /simulation/state` | – | `{current, history[]}` for chart hydration |
| `GET /consolidation-plan` | – | `ConsolidationPlan` (live plan when DRY_RUN=false) |
| `GET /nodes` | – | `NodeState[]` |
| `POST /model/train` | `{"epochs": 25, "regenerate": false}` | `202` + `TrainStatus` |
| `GET /model/status` | – | forecaster status (source, validation metrics, latency) + training progress |
| `GET /live/status` | – | last live-loop iteration (decision, plan, drain log) or `enabled: false` |
| `GET /metrics` | – | Prometheus text format |

Examples:

```bash
# forecast from a short window (calendar features are derived from timestamps; the window is padded to 60)
curl -s localhost:8000/forecast -H 'content-type: application/json' -d '{
  "window": [
    {"timestamp": "2026-01-07T09:58:00", "rps": 310, "memory_pressure_pct": 48.5, "queue_depth": 12},
    {"timestamp": "2026-01-07T09:59:00", "rps": 335, "memory_pressure_pct": 49.1, "queue_depth": 15},
    {"timestamp": "2026-01-07T10:00:00", "rps": 362, "memory_pressure_pct": 49.8, "queue_depth": 21}
  ]}'

# inject a 5x surge, then advance 15 simulated minutes
curl -s -X POST localhost:8000/simulation/inject-spike -H 'content-type: application/json' \
     -d '{"kind": "flash_surge", "magnitude": 5}'
curl -s -X POST 'localhost:8000/simulation/step?steps=15' | python -m json.tool | head -60

# consolidation plan
curl -s localhost:8000/consolidation-plan | python -m json.tool
```

`TelemetryPoint` fields: `timestamp` (ISO-8601), `rps ≥ 0`, `memory_pressure_pct ∈ [0, 100]`,
`queue_depth ≥ 0`, and optional `hour_sin/hour_cos/dow_sin/dow_cos`.

---

## 9. Prometheus metrics

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `sim_requests_per_second` | gauge | – | simulated incoming RPS |
| `sim_memory_pressure_pct` | gauge | – | simulated memory pressure |
| `sim_queue_depth` | gauge | – | simulated backlog |
| `sim_capacity_rps`, `sim_traffic_event_active` | gauge | `kind` | capacity used for queue dynamics; active event |
| `autoscaler_forecast_rps` | gauge | `horizon`, `quantile` | latest RPS forecast |
| `autoscaler_forecast_queue_depth` | gauge | `horizon`, `quantile` | latest queue forecast |
| `autoscaler_inference_latency_seconds` | histogram | – | forecast latency |
| `autoscaler_desired_replicas` / `autoscaler_ready_pods` / `autoscaler_min_replicas` | gauge | `arm` | per-arm replica state |
| `autoscaler_dropped_requests` / `autoscaler_idle_pod_minutes` | gauge | `arm` | cumulative since reset |
| `autoscaler_scaling_decisions_total` | counter | `action` | proactive decisions |
| `consolidator_hourly_cost_usd`, `consolidator_plan_savings_usd_per_hour`, `consolidator_active_nodes`, `consolidator_nodes_consolidated` | gauge | – | cost & consolidation |

Useful PromQL:

```promql
autoscaler_ready_pods                                  # reactive vs proactive over time
autoscaler_dropped_requests{arm="reactive"} - ignoring(arm) autoscaler_dropped_requests{arm="proactive"}
histogram_quantile(0.99, rate(autoscaler_inference_latency_seconds_bucket[5m]))
```

---

## 10. Configuration reference

All settings are environment variables (`control_plane/config.py`).

| Variable | Default | Meaning |
|---|---|---|
| `DRY_RUN` | `true` | `false` = patch the real HPA and drain real nodes |
| `TARGET_NAMESPACE` / `TARGET_DEPLOYMENT` / `TARGET_HPA` | `production` / `web-api` / `web-api` | workload under control |
| `POD_CAPACITY_RPS` | `50` | requests/s one ready pod serves |
| `MIN_REPLICAS` / `MAX_REPLICAS` | `2` / `50` | hard clamps |
| `POD_WARMUP_SECONDS` | `45` | container cold start |
| `SCALE_DOWN_COOLDOWN_SECONDS` | `300` | cooldown + stabilisation window |
| `HPA_TARGET_CPU_PCT` | `80` | reactive HPA target utilisation |
| `UTILIZATION_CEILING_PCT` | `75` | max CPU/memory on target nodes after packing |
| `UNDERUTILIZATION_PCT` | `30` | consolidation candidate threshold (CPU **and** memory) |
| `CONSOLIDATION_WINDOW_MINUTES` | `15` | rolling utilisation window |
| `CONSOLIDATION_INTERVAL_MINUTES` | `10` | min minutes between executed drains |
| `AUTO_CONSOLIDATE` | `true` | execute plans automatically in the digital twin |
| `ENABLE_NODE_DRAIN` | `true` | allow cordon + eviction in live mode (`false` = plan only) |
| `NODE_PRICES_JSON` | `{}` | override/add $/hr per instance type, e.g. `{"m6i.large":0.096}` |
| `LIVE_LOOP_ENABLED` / `LIVE_LOOP_INTERVAL_SECONDS` | `true` / `60` | live control loop |
| `PROMETHEUS_URL` | `http://prometheus:9090` | live telemetry source |
| `PROM_QUERY_RPS` / `PROM_QUERY_MEMORY` / `PROM_QUERY_QUEUE` | simulator metrics | PromQL for the three signals |
| `AUTO_TRAIN_ON_STARTUP` / `AUTO_TRAIN_EPOCHS` | `false` / `25` | train in the background if no checkpoint |
| `TORCH_THREADS` | `2` | inference threads |
| `SIM_SEED` / `SIM_START` / `SIM_FLASH_PER_DAY` | `7` / `2026-01-07T05:00:00` / `0.5` | digital twin |
| `SIM_AUTO_STEP_SECONDS` | `0` | > 0 advances the twin server-side every N seconds |
| `SIM_HISTORY_LIMIT` | `720` | chart history points kept |
| `CORS_ORIGINS` | `*` | comma-separated allowed origins |
| `LOG_LEVEL` | `INFO` | logging level |

---

## 11. Deploying to a real Kubernetes cluster

> Start with `ENABLE_NODE_DRAIN=false` (plan-only) and watch `GET /live/status` for a while before
> letting the consolidator cordon and evict anything.

1. **Build and publish the image.** Pre-training bakes the weights in:
   ```bash
   docker build --build-arg PRETRAIN=true -t <registry>/predictive-autoscaler:1.0.0 .
   docker push <registry>/predictive-autoscaler:1.0.0
   # local clusters: kind load docker-image predictive-autoscaler:latest  /  minikube image load ...
   ```
   Update `image:` in `k8s_manifests/deployment.yaml`.
2. **Prerequisites in the cluster:**
   * **metrics-server**: needed by the HPA, and optional for the consolidator's usage data;
   * **Prometheus**, reachable from the control plane, scraping your service's request-rate metrics;
   * a node autoscaler (Cluster Autoscaler or Karpenter) to remove nodes once they are empty.
3. **Configure the signals** in the ConfigMap in `deployment.yaml`: `PROMETHEUS_URL`, `PROM_QUERY_*`
   and the target names. Examples:
   ```promql
   # RPS (Prometheus client / ingress-nginx)
   sum(rate(http_requests_total{namespace="production",app="web-api"}[1m]))
   sum(rate(nginx_ingress_controller_requests{exported_service="web-api"}[1m]))
   # memory pressure (% of limit)
   avg(container_memory_working_set_bytes{namespace="production",pod=~"web-api-.*",container!=""}
       / container_spec_memory_limit_bytes{namespace="production",pod=~"web-api-.*",container!=""}) * 100
   # queue depth: any backlog gauge your app exports (in-flight requests, broker lag, ...)
   sum(web_api_queue_depth)
   ```
   Calibrate `POD_CAPACITY_RPS` with a load test: the RPS one pod sustains at its CPU request.
4. **Apply:**
   ```bash
   kubectl apply -f k8s_manifests/rbac.yaml
   kubectl apply -f k8s_manifests/target-workload.yaml   # or use your own Deployment
   kubectl apply -f k8s_manifests/hpa.yaml
   kubectl apply -f k8s_manifests/deployment.yaml
   kubectl -n autoscaler-system port-forward svc/predictive-autoscaler 8000:8000
   curl localhost:8000/live/status
   kubectl -n production get hpa web-api -w     # watch minReplicas move ahead of traffic
   ```
5. **Connect from your laptop instead** (no in-cluster deployment). The client falls back to
   `~/.kube/config` / `$KUBECONFIG`:
   ```bash
   export DRY_RUN=false PROMETHEUS_URL=http://localhost:9090 ENABLE_NODE_DRAIN=false
   kubectl -n monitoring port-forward svc/prometheus-server 9090:80 &
   uvicorn control_plane.main:app --port 8000
   ```

**RBAC (least privilege, `rbac.yaml`):**

* `deployments`: get/list/watch;
* `horizontalpodautoscalers`: get/list/watch/**patch**;
* `nodes`: get/list/watch/**patch** (cordon);
* `pods`: get/list/watch;
* `pods/eviction`: **create**;
* `poddisruptionbudgets`: get/list/watch;
* `metrics.k8s.io` nodes/pods: get/list.

It has no delete permissions and no write access to Deployments.

**Safety properties in live mode:**

* only `minReplicas` is changed, so the stock HPA remains the reactive safety net;
* actuation errors never crash the loop;
* drains go through the Eviction API, so PDBs are enforced twice (planner and API server);
* the control plane runs as a single replica with the `Recreate` strategy, so there is one writer;
* the container is non-root with all capabilities dropped and a RuntimeDefault seccomp profile;
* readiness, liveness and startup probes are on `/health`.

---

## 12. Testing

```bash
pytest -q
```

| Test file | Covers |
|---|---|
| `tests/test_ml_engine.py` | tensor contract `(B,60,7)→(B,2,3,2)`, P90 ≥ P50, shape validation, loss decreases, pinball loss = 0 when perfect, scaler round-trip, window padding, fallback never crashes, median latency < 50 ms (fallback and, if present, the trained checkpoint) |
| `tests/test_simulator.py` | 20,160 rows, 80% overnight drop, immediate 5x surge, super-linear backlog |
| `tests/test_scaler.py` | P90 scale-up, queue drain pods, cooldown + P50-gated scale-down (≤ 50%/step, ≥ P90), no flapping under noise, clamps, HPA cold-start drops, minReplicas floor |
| `tests/test_consolidator.py` | FFD drain + savings, 75% ceiling, PDB blocking, bare-pod blocking, GPU constraints, forecast-headroom rollback, 20–40% savings on the simulated cluster |
| `tests/test_api.py` | end-to-end FastAPI flow: health, dashboard, forecast, strict schemas, step, inject, plan, state, metrics names, reset |

---

## 13. Design decisions, extensions & limitations

**Beyond the original specification:**

* **Predictive floor + reactive safety net.** The proactive arm patches `minReplicas` and keeps the
  HPA, both in the twin and live, instead of replacing the HPA outright.
* **Forecast-aware consolidation.** It never drains capacity the P90 forecast says is about to be
  needed.
* **A faithful HPA twin**: sync period, metrics window, tolerance, scale-up policies and
  stabilisation all match Kubernetes defaults, which makes the reactive-vs-proactive comparison fair.
* **Monotone quantile head** (P90 ≥ P50 by construction) and **log-space queue modelling**.
* **Background retraining with hot reload** (`POST /model/train`), **auto-train on first boot**, and
  an **atomic checkpoint write**.
* **Contract-checked checkpoints** and `weights_only` loading.
* A **live control loop** with a Prometheus telemetry source and a live cluster adapter (metrics-server
  usage, PDB status, evictability rules for bare pods, mirror pods and `emptyDir`).
* **Strict schemas** (`extra="forbid"`), a Prometheus histogram for latency, and a pytest suite.

**Limitations to keep in mind:**

* The training data is synthetic. For production, retrain on your own Prometheus history: export the
  three signals at 1-minute resolution into the CSV columns from §7.2 and run `ml_engine.train`.
  Flash crowds with *no* precursor at all cannot be forecast by anyone. In that case the reactive HPA
  floor and the queue-drain term remain your protection.
* The simulated cluster provisions new nodes instantly. Real node provisioning adds 1–3 minutes, which
  only increases the value of acting on a 5–10 minute forecast.
* One control-plane replica manages one target HPA. Run one instance per workload (or extend
  `LiveController` to iterate over several targets).
* Instance prices are on-demand list prices. Override them with `NODE_PRICES_JSON` (spot,
  reservations, other instance types).

---

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| Dashboard badge says "heuristic fallback" | no checkpoint yet: run `python -m ml_engine.train`, or press **Train model**, or wait for auto-training |
| `pip install torch` fails on Windows with a missing file under `site-packages` | path too long: create the venv at a short path or enable Win32 long paths |
| Dashboard shows "API unreachable" | open it from `http://localhost:8000/` (same origin). When opened via `file://` it targets `http://localhost:8000` |
| `/live/status` shows `forbidden` | apply `rbac.yaml` and check the Deployment uses `serviceAccountName: predictive-autoscaler` |
| `/live/status` shows "Prometheus returned no telemetry" | check `PROMETHEUS_URL` and test each `PROM_QUERY_*` in the Prometheus UI |
| A node is never drained | read its reason in the table or in `GET /consolidation-plan` → `blocked[]` (PDB, bare pod, GPU, 75% ceiling, forecast headroom) |
| Inference latency > 50 ms | another CPU-heavy process (such as training) is competing; set `TORCH_THREADS` to 1–4 |
