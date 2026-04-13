# DARPA E3 Provenance GNN — Attack Detection

A Graph Neural Network pipeline for detecting cyberattacks in DARPA E3 provenance data (CDM18 format). The pipeline builds per-window provenance graphs from raw audit logs, audits and cleans the dataset, trains a GNN classifier, and optionally runs an IOC feature ablation study.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Recommended Workflow](#recommended-workflow)
- [Step 1 — Build Graphs](#step-1--build-graphs)
- [Step 2 — Audit & Clean Dataset](#step-2--audit--clean-dataset)
- [Step 3 — Train the GNN](#step-3--train-the-gnn)
- [Step 4 — Ablation Study (Optional)](#step-4--ablation-study-optional)
- [Command Reference](#command-reference)
- [Output Files](#output-files)
- [Notes & Tips](#notes--tips)

---

## Overview

| Script | Purpose |
|---|---|
| `build_provenance_graphs_v6.py` | Parse raw CDM18 Avro logs → 5-min sliding-window provenance graphs |
| `audit_graphs.py` | Quality-check and clean the graph dataset before training |
| `train_v6.py` | Train a GNN (RGCN / GAT / Hybrid) on the cleaned graph dataset |
| `train_ablation.py` | IOC feature ablation study — tests whether the GNN uses graph structure or just IOC flags |

The v6 pipeline introduces **tighter labeling** (attack windows require at least one direct IOC signal — attacker process, IP, or path — rather than mere time-range overlap), **14-dimensional node features** (up from 12), and **5-minute windows** (up from 15 min), yielding ~2 800 graphs from the DARPA E3 CADETS dataset.

---

## Repository Structure

```
.
├── build_provenance_graphs_v6.py   # Graph builder
├── audit_graphs.py                 # Dataset auditor / cleaner
├── train_v6.py                     # GNN trainer
├── train_ablation.py               # Ablation runner (imports train_v6)
├── gnn_graphs_v6/                  # Output of builder (created at runtime)
│   ├── manifest.json
│   ├── manifest_clean.json         # Created by audit step
│   └── graph_000000/ … graph_N/
│       ├── nodes.npy
│       ├── edges.npy
│       ├── edge_feats.npy
│       └── meta.json
└── runs/                           # Training run outputs (created at runtime)
```

---

## Requirements

```bash
pip install torch numpy scikit-learn matplotlib
pip install torch_geometric          # strongly recommended for RGCN/GAT layers
```

Python ≥ 3.8. Tested on CUDA 11+ with a GTX 1650 (4 GB VRAM). CPU-only mode works but is significantly slower for training.

---

## Recommended Workflow

```
raw CDM18 Avro logs
       │
       ▼
build_provenance_graphs_v6.py   →   gnn_graphs_v6/manifest.json
       │
       ▼
audit_graphs.py --fix            →   gnn_graphs_v6/manifest_clean.json
       │
       ▼
train_v6.py                      →   runs/<model>_<timestamp>/
       │  (optional)
       ▼
train_ablation.py                →   ablation_runs/<timestamp>/
```

---

## Step 1 — Build Graphs

Parse raw DARPA E3 CDM18 Avro files and produce one provenance graph per 5-minute sliding window.

**Runtime:** ~70 minutes (Pass 1 entity scan ~5 min, Pass 2 SQLite spill ~20 min, Pass 3 graph build ~45 min).

### Standard 5-minute windows

```bash
python build_provenance_graphs_v6.py \
    --data-dir "/media/cuckoo/One Touch/Darpa E3/Extracted data" \
    --output-dir ./gnn_graphs_v6 \
    --window-min 5
```

### 10-minute windows (compromise: fewer graphs, still fits in 4 GB VRAM)

```bash
python build_provenance_graphs_v6.py \
    --data-dir "..." \
    --output-dir ./gnn_graphs_v6_10m \
    --window-min 10
```

### Stricter labeling (require 2 IOC signals instead of 1)

```bash
python build_provenance_graphs_v6.py \
    --data-dir "..." \
    --output-dir ./gnn_graphs_v6 \
    --min-ioc-evidence 2
```

### Keep ambiguous windows (label them as benign instead of discarding)

```bash
python build_provenance_graphs_v6.py \
    --data-dir "..." \
    --output-dir ./gnn_graphs_v6 \
    --keep-ambiguous
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--data-dir` | *(required)* | Directory containing CDM18 Avro log files |
| `--output-dir` | *(required)* | Where to write graphs and `manifest.json` |
| `--window-min` | `5` | Sliding window size in minutes |
| `--min-ioc-evidence` | `1` | Minimum number of direct IOC signals (B/C/D) to label a window as attack |
| `--keep-ambiguous` | off | Include time-overlap-only windows, labeled as benign |
| `--max-edges-per-graph` | — | Cap edges per graph (useful if VRAM is very limited) |
| `--min-edges` | — | Skip windows with fewer events than this |

---

## Step 2 — Audit & Clean Dataset

Run **before training** to detect and fix labeling errors, corrupt files, size outliers, and duplicates. Always do a dry run first.

### Dry run — inspect only, change nothing

```bash
python audit_graphs.py --graphs-dir ./gnn_graphs_v6
```

### Fix everything: relabel A-only windows, discard bad graphs

```bash
python audit_graphs.py --graphs-dir ./gnn_graphs_v6 --fix
```

### Also remove huge graphs (top 3% by edge count) and move bad graphs to quarantine

```bash
python audit_graphs.py \
    --graphs-dir ./gnn_graphs_v6 \
    --fix --remove-huge --quarantine
```

### Deep integrity check (loads all `.npy` files — slow on large datasets)

```bash
python audit_graphs.py --graphs-dir ./gnn_graphs_v6 --fix --deep
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--graphs-dir` | *(required)* | Directory containing `manifest.json` |
| `--fix` | off | Apply all fixes and write `manifest_clean.json`. Without this flag, runs as dry-run only |
| `--remove-huge` | off | Discard graphs with > 92 000 edges (structural outliers) |
| `--quarantine` | off | Move discarded graph directories to `_quarantine/` (requires `--fix`) |
| `--deep` | off | Load all `.npy` files and check for NaN, shape errors, index bounds, zero variance |
| `--min-nodes` | `20` | Discard graphs with fewer nodes than this |
| `--min-edges` | `50` | Discard graphs with fewer edges than this |

**What the audit checks:**

1. Missing `.npy` / `meta.json` files
2. Node feature dimension mismatch (v5=12 vs v6=14 — mixed datasets cause silent errors)
3. A-only mislabeled attack graphs (time-overlap only, zero IOC evidence) → relabeled as benign
4. Huge graphs (structural outliers, top 3% by edge count)
5. Tiny graphs (below minimum node/edge thresholds)
6. Corrupt timestamps (`ts_min > ts_max`)
7. NumPy integrity issues (shape, NaN, index bounds, zero-variance features) — requires `--deep`
8. Duplicate graphs (same node count, edge count, and `ts_min`)
9. Class imbalance report with recommended focal loss settings

---

## Step 3 — Train the GNN

`train_v6.py` automatically prefers `manifest_clean.json` over `manifest.json` when both exist.

### Recommended run (hybrid5 model, GTX 1650)

```bash
python train_v6.py \
    --graphs-dir ./gnn_graphs_v6 \
    --model hybrid5 \
    --batch-size 4 --num-workers 0 \
    --epochs 150 --patience 25
```

### If OOM despite FP16 — use gradient accumulation

```bash
python train_v6.py \
    --graphs-dir ./gnn_graphs_v6 \
    --model hybrid5 \
    --batch-size 2 --accum-steps 2 --num-workers 0 \
    --epochs 150 --patience 25
```

### Resume an interrupted run

```bash
python train_v6.py \
    --graphs-dir ./gnn_graphs_v6 \
    --model hybrid5 --batch-size 4 \
    --resume ./runs/hybrid5_20260312_143022
```

### Compare all model architectures in one run

```bash
python train_v6.py \
    --graphs-dir ./gnn_graphs_v6 \
    --model all \
    --batch-size 4 --epochs 100
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--graphs-dir` | *(required)* | Graph dataset directory |
| `--model` | `hybrid5` | Architecture: `rgcn`, `gat`, `hybrid`, `hybrid4`, `hybrid5`, `both`, `all` |
| `--epochs` | `150` | Maximum training epochs |
| `--patience` | `25` | Early stopping patience (epochs without val improvement) |
| `--batch-size` | `4` | Graphs per batch |
| `--accum-steps` | `1` | Gradient accumulation steps. Effective batch = `batch_size × accum_steps` |
| `--lr` | `1e-3` | Learning rate |
| `--loss` | `focal` | Loss function: `focal` or `ce` |
| `--focal-gamma` | `2.0` | Focal loss gamma (increase to 3.0 for severe class imbalance) |
| `--hidden` | `128` | Hidden dimension size |
| `--num-layers` | `3` | Number of GNN layers |
| `--rgcn-bases` | `4` | RGCN basis decomposition count |
| `--gat-heads` | `4` | Number of GAT attention heads |
| `--dropout` | `0.3` | Dropout rate |
| `--threshold` | `0.35` | Initial decision threshold (auto-tuned on validation each epoch) |
| `--val-ratio` | `0.15` | Fraction of data for validation |
| `--test-ratio` | `0.10` | Fraction of data for test |
| `--fp16` / `--no-fp16` | on | FP16 mixed precision (halves VRAM; auto-disabled on CPU) |
| `--seed` | `42` | Random seed |
| `--device` | `auto` | `auto`, `cuda`, or `cpu` |
| `--resume` | — | Path to a previous run directory to resume from |
| `--num-workers` | `0` | DataLoader workers (keep at 0 on Windows) |

---

## Step 4 — Ablation Study (Optional)

Tests whether the GNN is genuinely learning graph structure or simply memorising the IOC flag features (`is_attacker_proc`, `is_attacker_ip`, `is_attacker_path`). Runs 4 experiments sequentially (5-min with/without IOC, 10-min with/without IOC). No graph rebuilding required — IOC features are zeroed at load time.

### Standard ablation across both window sizes

```bash
python train_ablation.py \
    --graphs-5m  ~/work/gnn_graphs_v6 \
    --graphs-10m ~/work/gnn_graphs_v6_10m \
    --seeds 42 123 999 \
    --epochs 150 --patience 25
```

### 5-minute ablation only (skip 10-minute)

```bash
python train_ablation.py \
    --graphs-5m ~/work/gnn_graphs_v6 \
    --seeds 42 123
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--graphs-5m` | *(required)* | Path to 5-min graph dataset |
| `--graphs-10m` | — | Path to 10-min graph dataset (omit to skip 10-min experiments) |
| `--seeds` | `42` | One or more random seeds; each experiment runs once per seed and results are averaged |
| `--epochs` | `150` | Max epochs per run |
| `--patience` | `25` | Early stopping patience |

---

## Output Files

### After `build_provenance_graphs_v6.py`

```
gnn_graphs_v6/
├── manifest.json          # Dataset index with labels, node/edge counts, timestamps
└── graph_000000/
    ├── nodes.npy          # Node feature matrix  [N × 14]
    ├── edges.npy          # Edge index            [2 × E]
    ├── edge_feats.npy     # Edge feature matrix  [E × 35]
    └── meta.json          # Per-graph metadata (label, timestamps, label_reason)
```

### After `audit_graphs.py --fix`

```
gnn_graphs_v6/
├── manifest_clean.json    # Cleaned manifest (auto-detected by train_v6.py)
└── _quarantine/           # Discarded graphs (only if --quarantine was used)
```

### After `train_v6.py`

```
runs/hybrid5_<timestamp>/
├── config.json            # Full argument snapshot
├── best_model.pt          # Best checkpoint (by validation F1)
├── progress.json          # Per-epoch metrics (updated live)
├── results_summary.json   # Final test metrics
├── roc_curve.png          # ROC curve plot
└── confusion_matrix.png   # Confusion matrix plot
```

### After `train_ablation.py`

```
ablation_runs/<timestamp>/
├── summary.json           # All 4 experiment results
├── summary.txt            # Human-readable comparison table
└── <exp>_seed<N>/         # Per-experiment run directories
```

---

## Notes & Tips

**VRAM management.** The default `--batch-size 4` with FP16 fits on a 4 GB GTX 1650. If you encounter OOM errors, switch to `--batch-size 2 --accum-steps 2` for an identical effective batch size.

**`--num-workers 0`.** Required on Windows due to multiprocessing limitations with PyTorch DataLoader. On Linux you can raise this to 2–4 for faster data loading.

**Class imbalance.** The audit step reports the attack/benign ratio and suggests focal loss gamma settings. If the ratio exceeds 1:5, consider `--focal-gamma 3.0` or adding `--remove-huge` to the audit step to trim the benign class.

**Manifest priority.** `train_v6.py` automatically uses `manifest_clean.json` when it exists in `--graphs-dir`, falling back to `manifest.json`. Always run the audit step before training.

**Telegram notifications.** `train_v6.py` sends epoch and completion notifications via Telegram if the bot token and chat ID at the top of the file are configured.
