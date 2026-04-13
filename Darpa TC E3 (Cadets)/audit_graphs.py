#!/usr/bin/env python3
"""
audit_graphs_v6.py  —  Graph quality audit + dataset cleaning
=============================================================
Run this BEFORE training on any graph dataset (v5 or v6).

What it checks and why
-----------------------

  Check 1 — MISSING FILES
    Any graph whose nodes.npy / edges.npy / edge_feats.npy / meta.json is
    missing on disk is broken and must be removed.

  Check 2 — FEATURE DIMENSION MISMATCH
    Graphs built by a different version of the builder have a different
    number of node features (v5=12, v6=14).  Mixed datasets cause silent
    shape errors in the model.  Flag them so you know what you have.

  Check 3 — A-ONLY MISLABELED ATTACK GRAPHS  (most impactful)
    A graph labeled attack=1 whose only evidence is a time-range overlap
    (label_conf=0 in v5, or label_reason contains only 'A:...' entries)
    is a mislabeled benign window.  In the v5 dataset, 92 out of 256
    attack graphs (36%) fall into this category.  These are the primary
    cause of the 89% accuracy ceiling.

    Action: re-label as benign=0  (they are benign — they just happen to
    fall inside an attack scenario's broad time window).

  Check 4 — SIZE OUTLIERS  (huge graphs)
    Graphs in the top 3% by edge count are structural outliers: they span
    periods of abnormally high system activity (e.g. CADETS data flood).
    They do not represent a typical 5-min or 15-min window and can distort
    both training (by dominating batches) and evaluation.

    Action: flag for inspection.  Default: keep but warn.  Use --remove-huge
    to discard them.

  Check 5 — TINY GRAPHS
    Graphs with fewer than --min-nodes nodes or --min-edges edges captured
    almost nothing during their window.  They carry no useful signal and
    add noise to the class distribution.

    Action: discard.

  Check 6 — CORRUPT TIMESTAMPS
    ts_min_ns > ts_max_ns means the graph has inverted timestamps, likely
    from a CDM parsing error.  The temporal edge features will be garbage.

    Action: discard.

  Check 7 — ZERO-VARIANCE NODE FEATURES
    Graphs where every node has the same feature vector are degenerate —
    all structure has collapsed into a single repeated point.  This usually
    means a file-read-only or registry-only window with no process activity.

    Action: discard.

  Check 8 — DUPLICATE GRAPHS
    Two graphs with the same (n_nodes, n_edges, ts_min_ns) are exact
    duplicates — they cover the same window twice.  Keep only one.

    Action: discard duplicates.

  Check 9 — CLASS IMBALANCE REPORT
    After all cleaning, report the final attack/benign split and the
    effective class weight the trainer will use.  If the ratio is worse
    than 1:5, suggest oversampling or adjusting focal loss gamma.

Output
------
  Writes a CLEAN manifest: <graphs_dir>/manifest_clean.json
  Optionally moves bad graphs to <graphs_dir>/_quarantine/

Usage
-----
  # Dry run — just analyse, change nothing
  python audit_graphs_v6.py --graphs-dir ./gnn_graphs_v6

  # Fix everything: relabel A-only, discard tiny/corrupt/duplicates
  python audit_graphs_v6.py --graphs-dir ./gnn_graphs_v6 --fix

  # Also remove huge graphs and quarantine bad ones on disk
  python audit_graphs_v6.py --graphs-dir ./gnn_graphs_v6 --fix --remove-huge --quarantine

  # Use the cleaned manifest for training:
  python train_v6.py --graphs-dir ./gnn_graphs_v6 ...
  # (train_v6 automatically prefers manifest_clean.json over manifest.json)
"""

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Thresholds  — tuned from analysis of DARPA E3 CADETS dataset
# ─────────────────────────────────────────────────────────────────────────────
# Huge graph: top 3% by edge count is a natural breakpoint in the distribution
# (gap between p97 ~92K and the cluster near 128K edges)
HUGE_EDGE_THRESHOLD   = 92_000

# Tiny graph: below p2 of the v5 15-min dataset; scales down for 5-min windows
TINY_NODE_DEFAULT     = 20
TINY_EDGE_DEFAULT     = 50

# Zero-variance: all node feature std < this across all nodes in the graph
ZERO_VAR_THRESHOLD    = 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def is_a_only(graph_entry):
    """True if ALL label reasons are time-overlap (A:...) with zero IOC evidence."""
    reasons = graph_entry.get("label_reason", [])
    if not reasons:
        return False
    return all(r.startswith("A:") for r in reasons)


def load_manifest(graphs_dir):
    gd = Path(graphs_dir)
    # Prefer manifest_clean if it already exists from a previous audit run
    for name in ("manifest_clean.json", "manifest.json"):
        p = gd / name
        if p.exists():
            print(f"[INFO] Loading manifest: {p}")
            return json.loads(p.read_text()), str(p)
    raise FileNotFoundError(f"No manifest.json found in {graphs_dir}")


def check_files_exist(graph_entry, graphs_dir):
    """Returns list of missing filenames."""
    gd   = Path(graphs_dir) / graph_entry["graph_id"]
    need = ["nodes.npy", "edges.npy", "edge_feats.npy", "meta.json"]
    return [f for f in need if not (gd / f).exists()]


def check_numpy_integrity(graph_entry, graphs_dir):
    """
    Loads the three .npy files and performs:
      - shape sanity (edges has 2 rows, edge_feats has correct cols)
      - node index bounds (all edge indices < n_nodes)
      - zero-variance node features
    Returns list of issue strings, or empty list if clean.
    """
    issues = []
    gd     = Path(graphs_dir) / graph_entry["graph_id"]
    try:
        nodes      = np.load(gd / "nodes.npy")
        edges      = np.load(gd / "edges.npy")
        edge_feats = np.load(gd / "edge_feats.npy")
    except Exception as e:
        return [f"numpy_load_error: {e}"]

    n_nodes = nodes.shape[0]
    n_edges = edges.shape[1] if edges.ndim == 2 else 0

    # Shape checks
    if edges.ndim != 2 or edges.shape[0] != 2:
        issues.append(f"edges_shape_wrong: {edges.shape}")
    if edge_feats.ndim != 2:
        issues.append(f"edge_feats_not_2d: {edge_feats.shape}")
    elif edge_feats.shape[0] != n_edges:
        issues.append(f"edge_feats_row_mismatch: "
                      f"edge_feats has {edge_feats.shape[0]} rows but edges has {n_edges} cols")

    # Index bounds
    if edges.ndim == 2 and edges.shape[0] == 2 and n_edges > 0:
        if edges.max() >= n_nodes or edges.min() < 0:
            issues.append(f"edge_index_out_of_bounds: "
                          f"max_idx={edges.max()} n_nodes={n_nodes}")

    # Zero-variance node features
    if nodes.shape[0] > 1:
        std_per_feat = nodes.std(axis=0)
        if std_per_feat.max() < ZERO_VAR_THRESHOLD:
            issues.append("zero_variance_node_features")

    # NaN / Inf
    for arr_name, arr in [("nodes", nodes), ("edges", edges), ("edge_feats", edge_feats)]:
        if not np.isfinite(arr.astype(float)).all():
            issues.append(f"non_finite_values_in_{arr_name}")

    return issues


def quarantine_graph(graph_entry, graphs_dir, quarantine_dir):
    """Move graph directory to quarantine."""
    src = Path(graphs_dir) / graph_entry["graph_id"]
    dst = Path(quarantine_dir) / graph_entry["graph_id"]
    if src.exists():
        shutil.move(str(src), str(dst))


# ─────────────────────────────────────────────────────────────────────────────
# Main audit
# ─────────────────────────────────────────────────────────────────────────────

def audit(args):
    graphs_dir = args.graphs_dir
    manifest, manifest_path = load_manifest(graphs_dir)
    graphs     = manifest["graphs"]
    node_fd    = manifest.get("node_feat_dim", 12)
    edge_fd    = manifest.get("edge_feat_dim", 35)

    print(f"\n{'='*70}")
    print(f"  Graph Quality Audit")
    print(f"  Dataset  : {graphs_dir}")
    print(f"  Graphs   : {len(graphs)}  "
          f"(attack={manifest.get('n_attack','?')}, "
          f"benign={manifest.get('n_benign','?')})")
    print(f"  Features : node_feat_dim={node_fd}  edge_feat_dim={edge_fd}")
    print(f"  Mode     : {'FIX' if args.fix else 'DRY RUN (no changes)'}")
    print(f"{'='*70}\n")

    # ── quarantine dir ────────────────────────────────────────────────────────
    quarantine_dir = None
    if args.quarantine and args.fix:
        quarantine_dir = os.path.join(graphs_dir, "_quarantine")
        os.makedirs(quarantine_dir, exist_ok=True)
        print(f"[INFO] Quarantine dir: {quarantine_dir}")

    # ── collect stats ─────────────────────────────────────────────────────────
    # All graphs keyed by graph_id so we can detect duplicates
    seen_signatures = {}  # (n_nodes, n_edges, ts_min_ns) -> graph_id

    issues_by_check = defaultdict(list)   # check_name -> [graph_ids]
    actions         = {}                  # graph_id -> "keep" | "discard" | "relabel_benign"
    relabel_info    = {}                  # graph_id -> new_label

    for g in graphs:
        gid    = g["graph_id"]
        label  = g["label"]
        n_node = g["n_nodes"]
        n_edge = g["n_edges"]
        ts_min = g.get("ts_min_ns", 0)
        ts_max = g.get("ts_max_ns", 1)
        gfd    = g.get("node_feat_dim", node_fd)
        actions[gid] = "keep"

        # ── Check 1: missing files ────────────────────────────────────────────
        missing = check_files_exist(g, graphs_dir)
        if missing:
            issues_by_check["missing_files"].append(
                (gid, label, f"missing: {missing}"))
            actions[gid] = "discard"
            continue   # no point running further checks

        # ── Check 2: feature dimension mismatch ──────────────────────────────
        if gfd != node_fd:
            issues_by_check["feat_dim_mismatch"].append(
                (gid, label, f"graph has node_feat_dim={gfd} but manifest says {node_fd}"))
            # Don't discard — just warn; train_v6.py pads/truncates gracefully

        # ── Check 3: A-only mislabeled attack graphs ──────────────────────────
        if label == 1 and is_a_only(g):
            issues_by_check["a_only_mislabel"].append(
                (gid, label, f"reasons={g.get('label_reason',[])}"))
            actions[gid]    = "relabel_benign"
            relabel_info[gid] = 0

        # ── Check 4: huge graphs ──────────────────────────────────────────────
        if n_edge > HUGE_EDGE_THRESHOLD:
            issues_by_check["huge_graph"].append(
                (gid, label, f"n_edges={n_edge} > {HUGE_EDGE_THRESHOLD}"))
            if args.remove_huge and actions[gid] == "keep":
                actions[gid] = "discard"

        # ── Check 5: tiny graphs ──────────────────────────────────────────────
        if n_node < args.min_nodes or n_edge < args.min_edges:
            issues_by_check["tiny_graph"].append(
                (gid, label, f"n_nodes={n_node}  n_edges={n_edge}"))
            if actions[gid] == "keep":
                actions[gid] = "discard"

        # ── Check 6: corrupt timestamps ───────────────────────────────────────
        if ts_min > ts_max:
            issues_by_check["corrupt_timestamp"].append(
                (gid, label, f"ts_min={ts_min} > ts_max={ts_max}"))
            if actions[gid] == "keep":
                actions[gid] = "discard"

        # ── Check 7 + 8 (numpy integrity + duplicates) only when --deep ──────
        if args.deep and actions[gid] not in ("discard",):
            integrity_issues = check_numpy_integrity(g, graphs_dir)
            if integrity_issues:
                issues_by_check["numpy_integrity"].append(
                    (gid, label, str(integrity_issues)))
                if actions[gid] == "keep":
                    actions[gid] = "discard"

        # ── Check 8: duplicates ───────────────────────────────────────────────
        sig = (n_node, n_edge, ts_min)
        if sig in seen_signatures:
            issues_by_check["duplicate"].append(
                (gid, label, f"duplicate of {seen_signatures[sig]}"))
            if actions[gid] == "keep":
                actions[gid] = "discard"
        else:
            seen_signatures[sig] = gid

    # ─────────────────────────────────────────────────────────────────────────
    # Print report
    # ─────────────────────────────────────────────────────────────────────────
    print("─" * 70)
    print("  AUDIT RESULTS")
    print("─" * 70)

    check_descriptions = {
        "missing_files":    "Check 1 — Missing .npy / meta.json files",
        "feat_dim_mismatch":"Check 2 — Node feature dimension mismatch",
        "a_only_mislabel":  "Check 3 — Attack graphs with ZERO IOC evidence (A-only)",
        "huge_graph":       "Check 4 — Huge graphs (structural outliers)",
        "tiny_graph":       "Check 5 — Tiny graphs (too few nodes/edges)",
        "corrupt_timestamp":"Check 6 — Corrupt timestamps (ts_min > ts_max)",
        "numpy_integrity":  "Check 7 — NumPy integrity issues (shape / NaN / bounds)",
        "duplicate":        "Check 8 — Duplicate graphs",
    }

    total_problems = 0
    for check_key, description in check_descriptions.items():
        items = issues_by_check.get(check_key, [])
        if not items:
            print(f"  ✓  {description}: 0 issues")
            continue
        total_problems += len(items)
        print(f"\n  ✗  {description}: {len(items)} graphs")
        # Print first 5 examples
        for gid, label, detail in items[:5]:
            print(f"       {gid}  label={label}  {detail}")
        if len(items) > 5:
            print(f"       ... and {len(items)-5} more")

    print()
    if total_problems == 0:
        print("  ✓  All checks passed — dataset is clean.")
    else:
        print(f"  Total graphs with issues: {total_problems}")

    # ─────────────────────────────────────────────────────────────────────────
    # Action summary
    # ─────────────────────────────────────────────────────────────────────────
    n_keep           = sum(1 for a in actions.values() if a == "keep")
    n_discard        = sum(1 for a in actions.values() if a == "discard")
    n_relabel_benign = sum(1 for a in actions.values() if a == "relabel_benign")

    print()
    print("─" * 70)
    print("  PROPOSED ACTIONS")
    print("─" * 70)
    print(f"  Keep as-is      : {n_keep}")
    print(f"  Re-label benign : {n_relabel_benign}  (A-only attack → benign=0)")
    print(f"  Discard         : {n_discard}")
    print(f"  ─────────────────────────────────────")
    print(f"  Clean dataset   : {n_keep + n_relabel_benign} graphs")

    # Compute new class balance
    final_graphs = []
    for g in graphs:
        gid = g["graph_id"]
        act = actions.get(gid, "keep")
        if act == "discard":
            continue
        gc = dict(g)
        if act == "relabel_benign":
            gc["label"]        = 0
            gc["label_reason"] = gc.get("label_reason", []) + ["AUDIT:relabeled_benign_a_only"]
        final_graphs.append(gc)

    n_atk_clean = sum(1 for g in final_graphs if g["label"] == 1)
    n_ben_clean = sum(1 for g in final_graphs if g["label"] == 0)
    ratio       = n_ben_clean / max(n_atk_clean, 1)
    w_atk       = n_ben_clean / max(n_atk_clean, 1)

    print()
    print("─" * 70)
    print("  CLEAN DATASET CLASS BALANCE")
    print("─" * 70)
    print(f"  Attack graphs : {n_atk_clean}")
    print(f"  Benign graphs : {n_ben_clean}")
    print(f"  Ratio         : 1 : {ratio:.1f}  (attack : benign)")
    print(f"  Class weight  : benign=1.000  attack={w_atk:.3f}")

    if ratio > 5:
        print(f"\n  ⚠  Imbalance ratio {ratio:.1f}:1 is high.")
        print(f"     Consider: --focal-gamma 3.0 or oversampling attack graphs.")
    elif ratio < 1.5:
        print(f"\n  ⚠  Ratio {ratio:.1f}:1 is nearly balanced — reduce focal gamma to 1.0.")
    else:
        print(f"\n  ✓  Imbalance is manageable. Default focal loss settings are fine.")

    # ─────────────────────────────────────────────────────────────────────────
    # Apply actions (only when --fix is set)
    # ─────────────────────────────────────────────────────────────────────────
    if not args.fix:
        print()
        print("─" * 70)
        print("  DRY RUN — no files changed.")
        print("  Re-run with --fix to apply all actions.")
        print("─" * 70)
        return

    print()
    print("─" * 70)
    print("  APPLYING FIXES ...")
    print("─" * 70)

    # Quarantine discarded graphs
    if quarantine_dir:
        q_count = 0
        for g in graphs:
            gid = g["graph_id"]
            if actions.get(gid) == "discard":
                quarantine_graph(g, graphs_dir, quarantine_dir)
                q_count += 1
        print(f"  Moved {q_count} graphs to quarantine: {quarantine_dir}")

    # Write clean manifest
    clean_manifest = dict(manifest)
    clean_manifest["graphs"]           = final_graphs
    clean_manifest["n_attack"]         = n_atk_clean
    clean_manifest["n_benign"]         = n_ben_clean
    clean_manifest["n_graphs"]         = len(final_graphs)
    clean_manifest["audit_applied"]    = True
    clean_manifest["audit_discarded"]  = n_discard
    clean_manifest["audit_relabeled"]  = n_relabel_benign

    clean_path = os.path.join(graphs_dir, "manifest_clean.json")
    with open(clean_path, "w") as f:
        json.dump(clean_manifest, f, indent=2)

    print(f"  Clean manifest written -> {clean_path}")
    print()
    print("  ✓  Done.  Use manifest_clean.json for training.")
    print(f"     train_v6.py will auto-detect it.")
    print("─" * 70)
    print()
    print("  NEXT STEP:")
    print(f"    python train_v6.py --graphs-dir {graphs_dir} --model hybrid5 \\")
    print(f"        --batch-size 4 --num-workers 0 --epochs 150 --patience 25")


# ─────────────────────────────────────────────────────────────────────────────
# train_v6 manifest discovery patch
# ─────────────────────────────────────────────────────────────────────────────
# Note: train_v6.py's discover_graphs() already prefers manifest_clean.json
# over manifest.json automatically when both exist.  No changes needed there.


def main():
    ap = argparse.ArgumentParser(
        description="Graph quality audit and cleaning for DARPA E3 GNN datasets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--graphs-dir",   required=True,
                    help="Directory containing manifest.json and graph_XXXXXX/ dirs")
    ap.add_argument("--fix",          action="store_true",
                    help="Apply all fixes and write manifest_clean.json. "
                         "Without this flag, runs as a dry-run analysis only.")
    ap.add_argument("--remove-huge",  action="store_true",
                    help=f"Discard graphs with > {HUGE_EDGE_THRESHOLD} edges "
                         f"(structural outliers, top 3%% by edge count).")
    ap.add_argument("--quarantine",   action="store_true",
                    help="Move discarded graph directories to _quarantine/ "
                         "instead of leaving them in place. Requires --fix.")
    ap.add_argument("--deep",         action="store_true",
                    help="Load all .npy files and check internal integrity "
                         "(NaN, shape, index bounds, zero-variance). "
                         "Slow on large datasets (reads all arrays from disk).")
    ap.add_argument("--min-nodes",    type=int, default=TINY_NODE_DEFAULT,
                    help="Discard graphs with fewer than this many nodes.")
    ap.add_argument("--min-edges",    type=int, default=TINY_EDGE_DEFAULT,
                    help="Discard graphs with fewer than this many edges.")
    args = ap.parse_args()

    if args.quarantine and not args.fix:
        print("[WARN] --quarantine has no effect without --fix")

    audit(args)


if __name__ == "__main__":
    main()
