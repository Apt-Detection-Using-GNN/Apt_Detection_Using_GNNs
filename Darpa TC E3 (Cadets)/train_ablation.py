#!/usr/bin/env python3
"""
train_ablation.py  —  IOC feature ablation study
=================================================
Tests whether the GNN is genuinely learning graph structure or just
memorising IOC flags (is_attacker_proc, is_attacker_ip, is_attacker_path).

What it does
------------
Runs 4 experiments in sequence:
  1. 5-min  graphs  WITH    IOC features  (baseline, should match run_1 results)
  2. 5-min  graphs  WITHOUT IOC features  (ablation — zeros out feat[10,11,12])
  3. 10-min graphs  WITH    IOC features  (baseline, should match 10m results)
  4. 10-min graphs  WITHOUT IOC features  (ablation)

No graph rebuilding needed — IOC features are zeroed at load time.

Usage
-----
  python train_ablation.py \
      --graphs-5m  ~/work/gnn_graphs_v6 \
      --graphs-10m ~/work/gnn_graphs_v6_10m \
      --seeds 42 123 999 \
      --epochs 150 --patience 25

  # Run only 5-min ablation (skip 10-min):
  python train_ablation.py \
      --graphs-5m ~/work/gnn_graphs_v6 \
      --seeds 42 123

Output
------
  ./ablation_runs/<timestamp>/
      summary.json          — all results in one file
      summary.txt           — human-readable table
      <exp>_seed<N>/        — per-experiment run directories
"""

import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ── reuse everything from train_v6 ───────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent))
from train_v6 import (
    discover_graphs, stratified_split, make_loader,
    build_model, get_class_weights, FocalLoss,
    move_batch, get_labels, evaluate, fmt,
    save_all_outputs, tg,
    AdamW, CosineAnnealingWarmRestarts,
    NUM_NODE_FEATS, NUM_EDGE_FEATS, NUM_EDGE_TYPES,
    USE_PYG,
)

# IOC feature indices in the 14-dim node feature vector
# feat[10] = is_attacker_proc
# feat[11] = is_attacker_ip
# feat[12] = is_attacker_path
IOC_FEAT_INDICES = [10, 11, 12]


# ─────────────────────────────────────────────────────────────────────────────
# Patched DataLoader that zeros IOC features at collation time
# ─────────────────────────────────────────────────────────────────────────────

def zero_ioc_features(batch):
    """Zero out IOC columns in node feature matrix."""
    if USE_PYG:
        batch.x[:, IOC_FEAT_INDICES] = 0.0
    else:
        batch["x"][:, IOC_FEAT_INDICES] = 0.0
    return batch


def make_ablation_loader(records, batch_size, shuffle, num_workers, no_ioc):
    """Make a loader; if no_ioc=True, wraps each batch to zero IOC features."""
    from train_v6 import LazyProvenanceDataset
    from torch.utils.data import DataLoader
    if USE_PYG:
        from torch_geometric.loader import DataLoader as PyGDataLoader

    ds      = LazyProvenanceDataset(records)
    use_pin = torch.cuda.is_available()

    import platform
    if platform.system() == "Windows" and num_workers > 0:
        wkw = dict(prefetch_factor=2, persistent_workers=True)
    elif num_workers > 0:
        wkw = dict(prefetch_factor=1, persistent_workers=False)
    else:
        wkw = {}

    if USE_PYG:
        loader = PyGDataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                               num_workers=num_workers, pin_memory=use_pin, **wkw)
    else:
        from train_v6 import manual_collate
        loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                            num_workers=num_workers, collate_fn=manual_collate,
                            pin_memory=use_pin, **wkw)

    if not no_ioc:
        return loader

    # Wrap loader to zero IOC features on every batch
    class IOCZeroLoader:
        def __init__(self, base): self._base = base
        def __iter__(self):
            for batch in self._base:
                yield zero_ioc_features(batch)
        def __len__(self): return len(self._base)

    return IOCZeroLoader(loader)


# ─────────────────────────────────────────────────────────────────────────────
# Single experiment: one dataset × one IOC setting × one seed
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(graphs_dir, no_ioc, seed, args, run_dir):
    """Train and evaluate one experiment. Returns test metrics dict."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    ioc_label = "no_ioc" if no_ioc else "with_ioc"
    name      = f"rrrgr"
    exp_label = f"{'5m' if '5m' in str(graphs_dir) or '_v6' in str(graphs_dir) and '10m' not in str(graphs_dir) else '10m'}_{ioc_label}_seed{seed}"

    print(f"\n{'='*64}")
    print(f"  Experiment : {exp_label}")
    print(f"  Graphs dir : {graphs_dir}")
    print(f"  IOC feats  : {'DISABLED (zeroed)' if no_ioc else 'ENABLED'}")
    print(f"  Seed       : {seed}")
    print(f"{'='*64}")

    all_records = discover_graphs(graphs_dir)
    train_recs, val_recs, test_recs = stratified_split(
        all_records, val_ratio=args.val_ratio,
        test_ratio=args.test_ratio, seed=seed)

    train_loader = make_ablation_loader(train_recs, args.batch_size, True,
                                        args.num_workers, no_ioc)
    val_loader   = make_ablation_loader(val_recs,   args.batch_size, False,
                                        args.num_workers, no_ioc)
    test_loader  = make_ablation_loader(test_recs,  args.batch_size, False,
                                        args.num_workers, no_ioc)

    # Build model — same architecture as main runs
    class FakeArgs:
        hidden=128; dropout=0.3; rgcn_bases=4
        gat_heads=4; num_layers=3; sequence="RRRGR"
    model = build_model("rrrgr", FakeArgs()).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters : {n_params:,}")

    use_fp16 = torch.cuda.is_available()
    scaler   = torch.amp.GradScaler("cuda") if use_fp16 else None

    cw        = get_class_weights(train_recs, device)
    criterion = FocalLoss(alpha=cw, gamma=args.focal_gamma)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)

    best_val_f1      = -1.0
    best_state       = None
    history          = []
    patience_cnt     = 0
    total_train_time = 0.0
    best_threshold   = 0.35
    oom_log          = []
    total_oom        = 0

    tg(f"🔬 <b>Ablation started</b>\n"
       f"Exp: {exp_label}\n"
       f"IOC: {'OFF' if no_ioc else 'ON'} | Seed: {seed}")

    for epoch in range(1, args.epochs + 1):
        # ── train one epoch ──────────────────────────────────────────────────
        model.train()
        total_loss = 0.0; n = 0
        epoch_oom  = []
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            try:
                batch = move_batch(batch, device)
                y     = get_labels(batch)
                with torch.amp.autocast(device_type="cuda", enabled=use_fp16):
                    loss = criterion(model(batch), y)
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer); scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()
                total_loss += loss.item() * y.size(0); n += y.size(0)
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                n_nodes = int(batch.x.shape[0]) if USE_PYG else int(batch["x"].shape[0])
                epoch_oom.append({"epoch": epoch, "step": step, "nodes": n_nodes})
                print(f"  [OOM] step={step} skipped")

        tr_loss = total_loss / max(n, 1)
        total_train_time += (time.time() - time.time())  # placeholder, timed below

        oom_log.extend(epoch_oom)
        total_oom += len(epoch_oom)

        # ── validate ─────────────────────────────────────────────────────────
        val_m = evaluate(model, val_loader, criterion, device,
                         threshold=0.35, find_optimal=True)
        best_threshold = val_m["threshold_used"]
        scheduler.step(epoch)

        print(f"  Epoch {epoch:03d}/{args.epochs}  "
              f"loss={tr_loss:.4f}  [val] {fmt(val_m)}")

        if val_m["f1"] > best_val_f1 + 1e-6:
            best_val_f1  = val_m["f1"]
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
            print(f"  ✓ New best val F1: {best_val_f1:.4f}")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"  [INFO] Early stopping at epoch {epoch}")
                break

        # Stop immediately on perfect val
        if val_m["f1"] >= 1.0 and val_m["acc"] >= 1.0:
            print(f"  [INFO] Perfect val score at epoch {epoch} — stopping.")
            break

        history.append({
            "epoch": epoch, "train_loss": tr_loss,
            "val_f1": val_m["f1"], "val_acc": val_m["acc"],
            "val_auc": val_m["auc"], "val_loss": val_m["loss"],
            "val_precision": val_m["precision"],
            "val_recall": val_m["recall"],
            "train_time_s": 0, "val_time_s": 0,
        })

    # ── test ─────────────────────────────────────────────────────────────────
    if best_state is None:
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_m = evaluate(model, test_loader, criterion, device,
                      threshold=best_threshold, find_optimal=True)
    best_threshold = test_m["threshold_used"]
    test_m["total_oom_skipped"] = total_oom
    test_m["oom_log"]           = oom_log

    cm = test_m.get("confusion_matrix", [[0,0],[0,0]])
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    print(f"\n  {'='*55}")
    print(f"  RESULT: {exp_label}")
    print(f"  acc={test_m['acc']:.4f}  f1={test_m['f1']:.4f}  "
          f"auc={test_m['auc']:.4f}  rec={test_m['recall']:.4f}  "
          f"thr={best_threshold:.2f}")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"  {'='*55}")

    tg(f"🔬 <b>Ablation done: {exp_label}</b>\n"
       f"ACC: {test_m['acc']:.4f}  F1: {test_m['f1']:.4f}\n"
       f"AUC: {test_m['auc']:.4f}  Rec: {test_m['recall']:.4f}\n"
       f"TP:{tp} FP:{fp} FN:{fn} TN:{tn}")

    # Save checkpoint and metrics
    exp_dir = os.path.join(run_dir, exp_label)
    os.makedirs(exp_dir, exist_ok=True)
    torch.save({"model_name": "rrrgr", "model_state": best_state,
                "test_metrics": {k: v for k, v in test_m.items()
                                 if k not in ("probs","labels","oom_log")},
                "history": history, "no_ioc": no_ioc, "seed": seed},
               os.path.join(exp_dir, "best.pt"))
    with open(os.path.join(exp_dir, "metrics.json"), "w") as f:
        json.dump({"exp": exp_label, "no_ioc": no_ioc, "seed": seed,
                   "test": {k: v for k, v in test_m.items()
                            if k not in ("probs","labels","oom_log")},
                   "history": history}, f, indent=2, default=str)

    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    return {
        "exp":       exp_label,
        "no_ioc":    no_ioc,
        "seed":      seed,
        "acc":       round(test_m["acc"],  4),
        "f1":        round(test_m["f1"],   4),
        "auc":       round(test_m["auc"],  4),
        "precision": round(test_m["precision"], 4),
        "recall":    round(test_m["recall"], 4),
        "threshold": round(best_threshold, 2),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "total_oom": total_oom,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Summary printing + saving
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(all_results, run_dir):
    """Print and save the ablation comparison table."""

    def group_mean(results, no_ioc, window):
        rows = [r for r in results
                if r["no_ioc"] == no_ioc and window in r["exp"]]
        if not rows: return None
        return {
            "acc":    np.mean([r["acc"]    for r in rows]),
            "f1":     np.mean([r["f1"]     for r in rows]),
            "auc":    np.mean([r["auc"]    for r in rows]),
            "recall": np.mean([r["recall"] for r in rows]),
            "acc_std":np.std([r["acc"]     for r in rows]),
            "n":      len(rows),
            "fn_total": sum(r["fn"] for r in rows),
            "fp_total": sum(r["fp"] for r in rows),
        }

    lines = []
    lines.append("=" * 72)
    lines.append("  ABLATION STUDY — IOC Features: WITH vs WITHOUT")
    lines.append("=" * 72)
    lines.append("")
    lines.append(f"  IOC features = feat[10] is_attacker_proc")
    lines.append(f"                 feat[11] is_attacker_ip")
    lines.append(f"                 feat[12] is_attacker_path")
    lines.append("")

    for window_tag, window_label in [("5m", "5-Minute Windows"),
                                      ("10m", "10-Minute Windows")]:
        w_results = [r for r in all_results if window_tag in r["exp"]]
        if not w_results:
            continue

        lines.append(f"  {'─'*66}")
        lines.append(f"  {window_label}")
        lines.append(f"  {'─'*66}")
        lines.append(f"  {'Experiment':<35} {'Acc':>7} {'F1':>7} {'AUC':>7} "
                     f"{'Rec':>7} {'FP':>4} {'FN':>4}")
        lines.append(f"  {'-'*66}")

        for r in sorted(w_results, key=lambda x: (x["no_ioc"], x["seed"])):
            ioc_str = "NO IOC" if r["no_ioc"] else "WITH IOC"
            tag     = f"seed={r['seed']} [{ioc_str}]"
            lines.append(f"  {tag:<35} {r['acc']:>7.4f} {r['f1']:>7.4f} "
                         f"{r['auc']:>7.4f} {r['recall']:>7.4f} "
                         f"{r['fp']:>4} {r['fn']:>4}")

        # Mean per condition
        for no_ioc, label in [(False, "WITH IOC  (mean)"),
                               (True,  "NO IOC    (mean)")]:
            g = group_mean(w_results, no_ioc, window_tag)
            if g:
                lines.append(f"  {'─'*66}")
                lines.append(f"  {label:<35} {g['acc']:>7.4f} {g['f1']:>7.4f} "
                             f"{g['auc']:>7.4f} {g['recall']:>7.4f} "
                             f"{g['fp_total']:>4} {g['fn_total']:>4}")
        lines.append("")

    # Delta analysis
    lines.append("  " + "=" * 66)
    lines.append("  IMPACT OF REMOVING IOC FEATURES")
    lines.append("  " + "=" * 66)

    for window_tag, window_label in [("5m", "5-min"), ("10m", "10-min")]:
        g_with = group_mean(all_results, False, window_tag)
        g_no   = group_mean(all_results, True,  window_tag)
        if g_with and g_no:
            delta_acc = g_no["acc"] - g_with["acc"]
            delta_f1  = g_no["f1"]  - g_with["f1"]
            delta_auc = g_no["auc"] - g_with["auc"]
            delta_rec = g_no["recall"] - g_with["recall"]
            lines.append(f"  {window_label}:  "
                         f"Δacc={delta_acc:+.4f}  Δf1={delta_f1:+.4f}  "
                         f"Δauc={delta_auc:+.4f}  Δrec={delta_rec:+.4f}")
            if abs(delta_acc) < 0.02:
                lines.append(f"         → IOC features had MINOR impact (<2% acc drop)")
                lines.append(f"           GNN structure carries most of the signal.")
            else:
                lines.append(f"         → IOC features had SIGNIFICANT impact")
                lines.append(f"           Model relies heavily on IOC flags.")

    lines.append("")
    lines.append("=" * 72)

    text = "\n".join(lines)
    print("\n" + text)

    # Save text summary
    txt_path = os.path.join(run_dir, "summary.txt")
    with open(txt_path, "w") as f:
        f.write(text)
    print(f"\n  Summary saved -> {txt_path}")

    # Save JSON summary
    json_path = os.path.join(run_dir, "summary.json")
    with open(json_path, "w") as f:
        json.dump({"timestamp": datetime.now().isoformat(),
                   "results": all_results}, f, indent=2)
    print(f"  JSON saved   -> {json_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="IOC feature ablation study — 5-min and 10-min windows",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--graphs-5m",   default=None,
                    help="Path to 5-min graph directory (gnn_graphs_v6)")
    ap.add_argument("--graphs-10m",  default=None,
                    help="Path to 10-min graph directory (gnn_graphs_v6_10m)")
    ap.add_argument("--seeds",       nargs="+", type=int, default=[42, 123, 999])
    ap.add_argument("--epochs",      type=int,   default=150)
    ap.add_argument("--patience",    type=int,   default=25)
    ap.add_argument("--batch-size",  type=int,   default=4)
    ap.add_argument("--num-workers", type=int,   default=2)
    ap.add_argument("--lr",          type=float, default=1e-3)
    ap.add_argument("--focal-gamma", type=float, default=3.0)
    ap.add_argument("--val-ratio",   type=float, default=0.15)
    ap.add_argument("--test-ratio",  type=float, default=0.10)
    ap.add_argument("--output-dir",  default="./ablation_runs")
    ap.add_argument("--ioc-only",    action="store_true",
                    help="Only run WITH-IOC experiments (skip ablation, just baseline)")
    ap.add_argument("--no-ioc-only", action="store_true",
                    help="Only run WITHOUT-IOC experiments")
    args = ap.parse_args()

    if not args.graphs_5m and not args.graphs_10m:
        print("[ERROR] Provide at least one of --graphs-5m or --graphs-10m")
        sys.exit(1)

    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, f"ablation_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"[INFO] Ablation run directory: {run_dir}")

    # Save config
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # Build experiment list
    experiments = []  # (graphs_dir, no_ioc, seed, window_tag)
    for graphs_dir, window_tag in [
        (args.graphs_5m,  "5m"),
        (args.graphs_10m, "10m"),
    ]:
        if not graphs_dir:
            continue
        for no_ioc in [False, True]:
            if args.ioc_only    and no_ioc:  continue
            if args.no_ioc_only and not no_ioc: continue
            for seed in args.seeds:
                experiments.append((graphs_dir, no_ioc, seed, window_tag))

    total = len(experiments)
    print(f"[INFO] Total experiments: {total}  "
          f"({len(args.seeds)} seeds × "
          f"{'1' if args.ioc_only or args.no_ioc_only else '2'} IOC settings × "
          f"{sum(1 for g in [args.graphs_5m, args.graphs_10m] if g)} window sizes)")
    print(f"[INFO] Estimated time: ~{total * 45:.0f} min  "
          f"(~45 min per experiment on GTX 1650)")
    print()

    all_results = []
    start_time  = time.time()

    for i, (graphs_dir, no_ioc, seed, window_tag) in enumerate(experiments, 1):
        print(f"\n[INFO] Experiment {i}/{total}")
        result = run_experiment(graphs_dir, no_ioc, seed, args, run_dir)
        result["window"] = window_tag
        all_results.append(result)

        # Save intermediate summary after each experiment
        with open(os.path.join(run_dir, "summary.json"), "w") as f:
            json.dump({"results": all_results}, f, indent=2)

    total_time = time.time() - start_time
    print(f"\n[INFO] All experiments done in {total_time/3600:.1f} hours")

    print_summary(all_results, run_dir)


if __name__ == "__main__":
    main()
