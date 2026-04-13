#!/usr/bin/env python3
"""
train_v6.py  —  DARPA E3 provenance GNN trainer
================================================
Designed for v6 graphs (14-node-feat, 5-min windows) on a GTX 1650 (4 GB VRAM).

Key changes from train_v2.py
-----------------------------
  1. 14-dim node features  — matches build_provenance_graphs_v6.py output.
     The two extra features (is_attacker_proc, is_attacker_ip) give the GNN
     a direct IOC signal, replacing structural inference.

  2. FP16 mixed-precision training  — torch.amp.autocast + GradScaler.
     Halves VRAM for activations. Safe for GTX 1650 (Turing, good FP16).
     Falls back to FP32 gracefully if CUDA is unavailable.

  3. Gradient accumulation  — --accum-steps N (default 1).
     Effective batch = batch_size * accum_steps without extra VRAM.
     Use --batch-size 2 --accum-steps 2 for identical effective batch of 4
     if you hit OOM on very large graphs.

  4. Larger RGCN basis (--rgcn-bases 4, was 2)  — more expressive relation
     decomposition for 32 edge types.  Marginal VRAM cost, meaningful accuracy
     gain on heterogeneous provenance graphs.

  5. Optimal threshold on validation  — already in v2 but now also applied
     at test time from the best-val-threshold, not a fixed default.

  6. NUM_NODE_FEATS = 14  (was 12).

  7. --loss focal (default) with gamma=2.0.  Works better than CE on the
     ~1:2.7 imbalance that remains after v6 ambiguous-window filtering.

  8. Larger LR schedule: T_0=20 T_mult=2 (was T_0=10) — allows the model
     more exploration before the first cosine restart.

  9. Progress JSON written every epoch for live monitoring.

 10. Resume from checkpoint works identically to v2.

Usage
-----
  python train_v6.py \\
      --graphs-dir ./gnn_graphs_v6 \\
      --model hybrid5 \\
      --batch-size 4 --num-workers 0 \\
      --epochs 150 --patience 25

  # If OOM despite FP16 (some very large graphs in dataset):
  python train_v6.py \\
      --graphs-dir ./gnn_graphs_v6 \\
      --model hybrid5 \\
      --batch-size 2 --accum-steps 2 --num-workers 0 \\
      --epochs 150 --patience 25

  # Resume an interrupted run:
  python train_v6.py \\
      --graphs-dir ./gnn_graphs_v6 \\
      --model hybrid5 --batch-size 4 \\
      --resume ./runs/hybrid5_20260312_143022

Dependencies
------------
  pip install torch numpy scikit-learn matplotlib
  pip install torch_geometric    # strongly recommended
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
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, roc_curve,
)

# ── Telegram notifications ────────────────────────────────────────────────────
TELEGRAM_TOKEN   = "7883276514:AAGHxnkB00YbalbVchTyo_vzy_icvHqZy9Q"
TELEGRAM_CHAT_ID = "5245569388"

def tg(msg):
    """Send Telegram message — silently fails if no network."""
    try:
        import urllib.request, urllib.parse
        url  = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        data = urllib.parse.urlencode({
            "chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML",
        }).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
    except Exception:
        pass

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARN] matplotlib not found — plots disabled. pip install matplotlib")

try:
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as PyGDataLoader
    from torch_geometric.nn import (
        RGCNConv, GATConv, global_mean_pool, global_max_pool,
    )
    USE_PYG = True
    print("[INFO] torch_geometric found — using PyG conv layers.")
except ImportError:
    USE_PYG = False
    print("[INFO] torch_geometric NOT found — using manual sparse implementations.")


# ============================================================================
# Constants  —  v6: 14 node features
# ============================================================================

NUM_NODE_FEATS = 14   # ← was 12 in v2; v6 adds is_attacker_proc + is_attacker_ip
NUM_EDGE_FEATS = 35
NUM_EDGE_TYPES = 32


# ============================================================================
# 1.  LAZY DATASET
# ============================================================================

class GraphRecord:
    __slots__ = ("graph_dir", "label", "graph_id", "n_nodes", "n_edges",
                 "ts_min", "ts_max")

    def __init__(self, graph_dir, meta):
        self.graph_dir = Path(graph_dir)
        self.label     = int(meta["label"])
        self.graph_id  = meta["graph_id"]
        self.n_nodes   = int(meta["n_nodes"])
        self.n_edges   = int(meta["n_edges"])
        self.ts_min    = float(meta.get("ts_min_ns", 0))
        self.ts_max    = float(meta.get("ts_max_ns", 0))


def discover_graphs(graphs_dir, max_graphs=0):
    graphs_dir = Path(graphs_dir)
    # Prefer the audited/cleaned manifest if it exists
    for candidate in ("manifest_clean.json", "manifest.json"):
        manifest_path = graphs_dir / candidate
        if manifest_path.exists():
            print(f"[INFO] Using manifest: {manifest_path.name}")
            break
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        # Verify node_feat_dim matches expectations
        nfd = manifest.get("node_feat_dim", NUM_NODE_FEATS)
        if nfd != NUM_NODE_FEATS:
            print(f"[WARN] manifest node_feat_dim={nfd} but NUM_NODE_FEATS={NUM_NODE_FEATS}. "
                  f"Make sure you're using v6 graphs built with build_provenance_graphs_v6.py")
        dirs = [graphs_dir / g["graph_id"] for g in manifest["graphs"]]
    else:
        dirs = sorted(p for p in graphs_dir.iterdir() if p.is_dir())
    if max_graphs > 0:
        dirs = dirs[:max_graphs]

    records, missing = [], 0
    for d in dirs:
        mp = d / "meta.json"
        if not mp.exists():
            missing += 1; continue
        try:
            records.append(GraphRecord(d, json.loads(mp.read_text())))
        except Exception as e:
            print(f"[WARN] {d.name}: {e}"); missing += 1

    n_atk = sum(r.label for r in records)
    print(f"[INFO] Discovered {len(records)} graphs  "
          f"(attack={n_atk}, benign={len(records)-n_atk}, skipped={missing})")
    return records


def load_graph_arrays(record: GraphRecord):
    d = record.graph_dir
    nodes      = np.load(d / "nodes.npy").astype(np.float32)
    edges      = np.load(d / "edges.npy").astype(np.int64)
    edge_feats = np.load(d / "edge_feats.npy").astype(np.float32)
    edge_types = np.argmax(edge_feats[:, :NUM_EDGE_TYPES], axis=1).astype(np.int64)

    # Pad or truncate node features to NUM_NODE_FEATS
    # (handles v5 graphs with 12 features gracefully if mixed dataset)
    if nodes.shape[1] < NUM_NODE_FEATS:
        pad = np.zeros((nodes.shape[0], NUM_NODE_FEATS - nodes.shape[1]), dtype=np.float32)
        nodes = np.concatenate([nodes, pad], axis=1)
    elif nodes.shape[1] > NUM_NODE_FEATS:
        nodes = nodes[:, :NUM_NODE_FEATS]

    ts_span = max(record.ts_max - record.ts_min, 1.0)
    graph_feats = np.array([
        np.log1p(record.n_nodes),
        np.log1p(record.n_edges),
        np.log1p(ts_span / 1e9),
    ], dtype=np.float32)

    return {
        "nodes":       nodes,
        "edge_index":  edges,
        "edge_feats":  edge_feats,
        "edge_types":  edge_types,
        "graph_feats": graph_feats,
        "label":       record.label,
    }


class LazyProvenanceDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec  = self.records[idx]
        data = load_graph_arrays(rec)
        if USE_PYG:
            return Data(
                x           = torch.from_numpy(data["nodes"]),
                edge_index  = torch.from_numpy(data["edge_index"]),
                edge_attr   = torch.from_numpy(data["edge_feats"]),
                edge_type   = torch.from_numpy(data["edge_types"]),
                graph_feats = torch.from_numpy(data["graph_feats"]).unsqueeze(0),
                y           = torch.tensor([data["label"]], dtype=torch.long),
            )
        else:
            return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray)
                        else torch.tensor(v, dtype=torch.long))
                    for k, v in data.items()}


def manual_collate(batch):
    xs, eis, efs, ets, gfs, ys, bvecs = [], [], [], [], [], [], []
    offset = 0
    for i, g in enumerate(batch):
        n = g["nodes"].shape[0]
        xs.append(g["nodes"])
        eis.append(g["edge_index"] + offset)
        efs.append(g["edge_feats"])
        ets.append(g["edge_types"])
        gfs.append(g["graph_feats"].unsqueeze(0))
        ys.append(g["label"])
        bvecs.append(torch.full((n,), i, dtype=torch.long))
        offset += n
    return {
        "x":           torch.cat(xs),
        "edge_index":  torch.cat(eis, dim=1),
        "edge_attr":   torch.cat(efs),
        "edge_type":   torch.cat(ets),
        "graph_feats": torch.cat(gfs),
        "y":           torch.tensor(ys, dtype=torch.long),
        "batch":       torch.cat(bvecs),
    }


def make_loader(records, batch_size, shuffle, num_workers):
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
        return PyGDataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                             num_workers=num_workers, pin_memory=use_pin, **wkw)
    else:
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, collate_fn=manual_collate,
                          pin_memory=use_pin, **wkw)


def stratified_split(records, val_ratio, test_ratio, seed):
    rng    = random.Random(seed)
    attack = [r for r in records if r.label == 1]
    benign = [r for r in records if r.label == 0]
    rng.shuffle(attack); rng.shuffle(benign)

    def _split(lst, vr, tr):
        n  = len(lst)
        nt = max(1, int(n * tr))
        nv = max(1, int(n * vr))
        return lst[nt+nv:], lst[nt:nt+nv], lst[:nt]

    a_tr, a_va, a_te = _split(attack, val_ratio, test_ratio)
    b_tr, b_va, b_te = _split(benign, val_ratio, test_ratio)
    train = a_tr + b_tr; rng.shuffle(train)
    val   = a_va + b_va; rng.shuffle(val)
    test  = a_te + b_te; rng.shuffle(test)
    print(f"[INFO] Stratified split:")
    print(f"       train={len(train):4d}  (atk={len(a_tr)}, ben={len(b_tr)})")
    print(f"       val  ={len(val):4d}  (atk={len(a_va)}, ben={len(b_va)})")
    print(f"       test ={len(test):4d}  (atk={len(a_te)}, ben={len(b_te)})")
    return train, val, test


# ============================================================================
# 2.  SHARED BUILDING BLOCKS
# ============================================================================

class EdgeProjection(nn.Module):
    """Projects 35-dim edge features → small edge_dim (memory-efficient).
    Caps edge_dim at 32; the signal is added as a lightweight correction."""
    def __init__(self, edge_feat_dim, hidden):
        super().__init__()
        self.edge_dim = min(32, hidden)
        self.proj = nn.Linear(edge_feat_dim, self.edge_dim)
        self.gate = nn.Linear(self.edge_dim, hidden)

    def forward(self, edge_attr):
        return self.proj(edge_attr)   # (E, edge_dim)

    def to_node_dim(self, e):
        return torch.sigmoid(self.gate(e))  # (E, hidden)


def _add_edge_info(x, ei, e_proj_module, e_small):
    """Scatter-mean edge projections into destination nodes."""
    dst      = ei[1]
    e_hidden = e_proj_module.to_node_dim(e_small).to(x.dtype)  # match x dtype (FP32 or FP16)
    edge_agg = torch.zeros_like(x)
    edge_agg.index_add_(0, dst, e_hidden)
    deg = torch.bincount(dst, minlength=x.size(0)).float().unsqueeze(1).clamp(min=1)
    del e_hidden
    return x + edge_agg / deg


def _pool_pyg(x, batch, graph_feats):
    g = torch.cat([global_mean_pool(x, batch),
                   global_max_pool(x, batch)], dim=1)
    return torch.cat([g, graph_feats], dim=1)


def _pool_manual(x, batch_vec, graph_feats):
    n_g = int(batch_vec.max().item()) + 1
    d   = x.size(1)
    mp  = torch.zeros(n_g, d, device=x.device, dtype=x.dtype)
    xp  = torch.full((n_g, d), -1e9, device=x.device, dtype=x.dtype)
    mp.index_add_(0, batch_vec, x)
    cnt = torch.bincount(batch_vec, minlength=n_g).float().unsqueeze(1).clamp(min=1)
    mp  = mp / cnt
    idx = batch_vec.unsqueeze(1).expand_as(x)
    xp.scatter_reduce_(0, idx, x, reduce="amax", include_self=True)
    return torch.cat([torch.cat([mp, xp], dim=1), graph_feats], dim=1)


def _make_clf(hidden, num_classes, dropout):
    return nn.Sequential(
        nn.Linear(hidden * 2 + 3, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2),    nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden // 2, num_classes),
    )


# ============================================================================
# 3.  MODELS
# ============================================================================

HYBRID_SEQUENCES = {
    "hybrid":  "RGR",
    "hybrid4": "RRRG",
    "hybrid5": "RRGRR",
}

if USE_PYG:

    class FlexHybrid(nn.Module):
        """Flexible hybrid GNN: any sequence of R (RGCN) and G (GAT) layers."""
        def __init__(self, in_feats, hidden, sequence="RRGRR", num_classes=2,
                     num_relations=NUM_EDGE_TYPES, num_bases=4,
                     heads=4, dropout=0.3, **_):
            super().__init__()
            self.sequence   = sequence.upper()
            nb = num_bases if num_bases > 0 else None
            self.input_proj = nn.Linear(in_feats, hidden)
            self.edge_proj  = EdgeProjection(NUM_EDGE_FEATS, hidden)
            self.convs = nn.ModuleList()
            self.bns   = nn.ModuleList()
            for lt in self.sequence:
                if lt == "R":
                    self.convs.append(RGCNConv(hidden, hidden,
                                               num_relations=num_relations,
                                               num_bases=nb))
                else:
                    self.convs.append(GATConv(hidden, hidden, heads=heads,
                                              dropout=dropout, concat=False))
                self.bns.append(nn.BatchNorm1d(hidden))
            self.drop = nn.Dropout(dropout)
            self.clf  = _make_clf(hidden, num_classes, dropout)

        def forward(self, data):
            x, ei, ea, et = (data.x, data.edge_index,
                              data.edge_attr, data.edge_type)
            batch = data.batch
            gf    = data.graph_feats
            x       = F.relu(self.input_proj(x))
            e_small = self.edge_proj(ea)
            for lt, conv, bn in zip(self.sequence, self.convs, self.bns):
                x_in = x
                x    = conv(x, ei, et) if lt == "R" else conv(x, ei)
                x    = _add_edge_info(x, ei, self.edge_proj, e_small)
                x    = bn(x); x = F.relu(x); x = self.drop(x)
                x    = x + x_in
            return self.clf(_pool_pyg(x, batch, gf))


    class RGCN(nn.Module):
        def __init__(self, in_feats, hidden, num_classes=2,
                     num_relations=NUM_EDGE_TYPES, num_layers=3,
                     dropout=0.3, num_bases=4, **_):
            super().__init__()
            nb = num_bases if num_bases > 0 else None
            self.input_proj = nn.Linear(in_feats, hidden)
            self.edge_proj  = EdgeProjection(NUM_EDGE_FEATS, hidden)
            self.convs = nn.ModuleList([
                RGCNConv(hidden, hidden, num_relations=num_relations, num_bases=nb)
                for _ in range(num_layers)])
            self.bns  = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
            self.drop = nn.Dropout(dropout)
            self.clf  = _make_clf(hidden, num_classes, dropout)

        def forward(self, data):
            x, ei, ea, et = data.x, data.edge_index, data.edge_attr, data.edge_type
            batch = data.batch; gf = data.graph_feats
            x       = F.relu(self.input_proj(x))
            e_small = self.edge_proj(ea)
            for conv, bn in zip(self.convs, self.bns):
                x_in = x; x = conv(x, ei, et)
                x = _add_edge_info(x, ei, self.edge_proj, e_small)
                x = bn(x); x = F.relu(x); x = self.drop(x); x = x + x_in
            return self.clf(_pool_pyg(x, batch, gf))


    class GAT(nn.Module):
        def __init__(self, in_feats, hidden, num_classes=2,
                     heads=4, num_layers=3, dropout=0.3, **_):
            super().__init__()
            self.input_proj = nn.Linear(in_feats, hidden)
            self.edge_proj  = EdgeProjection(NUM_EDGE_FEATS, hidden)
            self.convs = nn.ModuleList([
                GATConv(hidden, hidden, heads=heads, dropout=dropout, concat=False)
                for _ in range(num_layers)])
            self.bns  = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
            self.drop = nn.Dropout(dropout)
            self.clf  = _make_clf(hidden, num_classes, dropout)

        def forward(self, data):
            x, ei, ea = data.x, data.edge_index, data.edge_attr
            batch = data.batch; gf = data.graph_feats
            x       = F.relu(self.input_proj(x))
            e_small = self.edge_proj(ea)
            for conv, bn in zip(self.convs, self.bns):
                x_in = x; x = conv(x, ei)
                x = _add_edge_info(x, ei, self.edge_proj, e_small)
                x = bn(x); x = F.elu(x); x = self.drop(x); x = x + x_in
            return self.clf(_pool_pyg(x, batch, gf))

else:
    # ── Manual implementations (no PyG) ──────────────────────────────────────

    class _RGCNLayer(nn.Module):
        def __init__(self, in_dim, out_dim, num_relations, num_bases=4):
            super().__init__()
            nb = min(num_bases, num_relations)
            # Basis decomposition: W_r = sum_b a_{rb} * V_b
            self.bases  = nn.Parameter(torch.empty(nb, in_dim, out_dim))
            self.coeffs = nn.Parameter(torch.empty(num_relations, nb))
            self.W_self = nn.Linear(in_dim, out_dim, bias=True)
            nn.init.xavier_uniform_(self.bases)
            nn.init.xavier_uniform_(self.coeffs)
            self._num_rel = num_relations

        def forward(self, x, edge_index, edge_type):
            # Build per-relation weight matrices via basis decomposition
            W = torch.einsum("rb,bio->rio", self.coeffs, self.bases)  # (R, in, out)
            out = self.W_self(x)
            src, dst = edge_index[0], edge_index[1]
            for r in range(self._num_rel):
                mask = (edge_type == r)
                if not mask.any(): continue
                msg = x[src[mask]] @ W[r]
                out.index_add_(0, dst[mask], msg)
            return out

    class _GATLayer(nn.Module):
        def __init__(self, in_dim, out_dim, dropout=0.3):
            super().__init__()
            self.W     = nn.Linear(in_dim, out_dim, bias=False)
            self.a_src = nn.Linear(out_dim, 1, bias=False)
            self.a_dst = nn.Linear(out_dim, 1, bias=False)
            self.drop  = nn.Dropout(dropout)
            self.leaky = nn.LeakyReLU(0.2)

        def forward(self, x, edge_index):
            h   = self.W(x); src, dst = edge_index[0], edge_index[1]
            e   = self.leaky(self.a_src(h)[src] + self.a_dst(h)[dst]).squeeze(-1)
            n   = h.size(0)
            max_e = torch.full((n,), -1e9, device=x.device, dtype=x.dtype)
            max_e.scatter_reduce_(0, dst, e, reduce="amax", include_self=True)
            exp_e = torch.exp(e - max_e[dst])
            denom = torch.zeros(n, device=x.device, dtype=x.dtype)
            denom.index_add_(0, dst, exp_e)
            alpha = self.drop(exp_e / denom[dst].clamp(min=1e-9))
            out   = torch.zeros_like(h)
            out.index_add_(0, dst, h[src] * alpha.unsqueeze(1))
            return out

    class FlexHybrid(nn.Module):
        def __init__(self, in_feats, hidden, sequence="RRGRR", num_classes=2,
                     num_relations=NUM_EDGE_TYPES, dropout=0.3, num_bases=4, **_):
            super().__init__()
            self.sequence   = sequence.upper()
            self.input_proj = nn.Linear(in_feats, hidden)
            self.edge_proj  = EdgeProjection(NUM_EDGE_FEATS, hidden)
            self.convs = nn.ModuleList()
            self.bns   = nn.ModuleList()
            for lt in self.sequence:
                self.convs.append(
                    _RGCNLayer(hidden, hidden, num_relations, num_bases)
                    if lt == "R" else _GATLayer(hidden, hidden, dropout))
                self.bns.append(nn.BatchNorm1d(hidden))
            self.drop = nn.Dropout(dropout)
            self.clf  = _make_clf(hidden, num_classes, dropout)

        def forward(self, batch):
            x  = batch["x"]; ei = batch["edge_index"]; ea = batch["edge_attr"]
            et = batch["edge_type"]; bv = batch["batch"]; gf = batch["graph_feats"]
            x       = F.relu(self.input_proj(x))
            e_small = self.edge_proj(ea)
            for lt, conv, bn in zip(self.sequence, self.convs, self.bns):
                x_in = x
                x    = conv(x, ei, et) if lt == "R" else conv(x, ei)
                x    = _add_edge_info(x, ei, self.edge_proj, e_small)
                x    = bn(x); x = F.relu(x); x = self.drop(x); x = x + x_in
            return self.clf(_pool_manual(x, bv, gf))

    class RGCN(nn.Module):
        def __init__(self, in_feats, hidden, num_classes=2,
                     num_relations=NUM_EDGE_TYPES, num_layers=3,
                     dropout=0.3, num_bases=4, **_):
            super().__init__()
            self.input_proj = nn.Linear(in_feats, hidden)
            self.edge_proj  = EdgeProjection(NUM_EDGE_FEATS, hidden)
            self.convs = nn.ModuleList([
                _RGCNLayer(hidden, hidden, num_relations, num_bases)
                for _ in range(num_layers)])
            self.bns  = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
            self.drop = nn.Dropout(dropout)
            self.clf  = _make_clf(hidden, num_classes, dropout)

        def forward(self, batch):
            x  = batch["x"]; ei = batch["edge_index"]; ea = batch["edge_attr"]
            et = batch["edge_type"]; bv = batch["batch"]; gf = batch["graph_feats"]
            x       = F.relu(self.input_proj(x))
            e_small = self.edge_proj(ea)
            for conv, bn in zip(self.convs, self.bns):
                x_in = x; x = conv(x, ei, et)
                x = _add_edge_info(x, ei, self.edge_proj, e_small)
                x = bn(x); x = F.relu(x); x = self.drop(x); x = x + x_in
            return self.clf(_pool_manual(x, bv, gf))

    class GAT(nn.Module):
        def __init__(self, in_feats, hidden, num_classes=2,
                     num_layers=3, dropout=0.3, **_):
            super().__init__()
            self.input_proj = nn.Linear(in_feats, hidden)
            self.edge_proj  = EdgeProjection(NUM_EDGE_FEATS, hidden)
            self.convs = nn.ModuleList([
                _GATLayer(hidden, hidden, dropout) for _ in range(num_layers)])
            self.bns  = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
            self.drop = nn.Dropout(dropout)
            self.clf  = _make_clf(hidden, num_classes, dropout)

        def forward(self, batch):
            x  = batch["x"]; ei = batch["edge_index"]; ea = batch["edge_attr"]
            bv = batch["batch"]; gf = batch["graph_feats"]
            x       = F.relu(self.input_proj(x))
            e_small = self.edge_proj(ea)
            for conv, bn in zip(self.convs, self.bns):
                x_in = x; x = conv(x, ei)
                x = _add_edge_info(x, ei, self.edge_proj, e_small)
                x = bn(x); x = F.elu(x); x = self.drop(x); x = x + x_in
            return self.clf(_pool_manual(x, bv, gf))


# ============================================================================
# 4.  TRAINING & EVALUATION
# ============================================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha     = alpha
        self.gamma     = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt      = torch.exp(-ce_loss)
        focal   = (1 - pt) ** self.gamma * ce_loss
        if self.reduction == "mean": return focal.mean()
        if self.reduction == "sum":  return focal.sum()
        return focal


def get_class_weights(records, device):
    n_pos = sum(r.label for r in records)
    n_neg = len(records) - n_pos
    w_pos = n_neg / max(n_pos, 1)
    print(f"[INFO] Class weights — benign: 1.000  attack: {w_pos:.3f}")
    return torch.tensor([1.0, w_pos], dtype=torch.float, device=device)


def move_batch(batch, device):
    if USE_PYG: return batch.to(device)
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def get_labels(batch):
    return batch.y.view(-1) if USE_PYG else batch["y"]


def train_epoch(model, loader, optimizer, criterion, device,
                scaler, accum_steps=1, oom_log=None):
    """
    One training epoch with FP16 mixed precision + gradient accumulation.

    OOM handling
    ------------
    If a batch triggers CUDA OutOfMemoryError the batch is skipped —
    gradients cleared, CUDA cache freed — and the event is appended to
    oom_log (a list passed by the caller).  Training continues on the
    next batch so the run never crashes from a single large graph.
    """
    model.train()
    total_loss = 0.0; n = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        try:
            batch = move_batch(batch, device)
            y     = get_labels(batch)

            with torch.amp.autocast(device_type="cuda",
                                     enabled=(scaler is not None)):
                loss = criterion(model(batch), y) / accum_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * accum_steps * y.size(0)
            n += y.size(0)

            if (step + 1) % accum_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()

        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            n_nodes = int(batch.x.shape[0]) if USE_PYG else int(batch["x"].shape[0])
            n_edges = int(batch.edge_index.shape[1]) if USE_PYG else int(batch["edge_index"].shape[1])
            msg = (f"  [OOM] epoch step={step}  "
                   f"batch_nodes={n_nodes}  batch_edges={n_edges}  — skipped")
            print(msg)
            if oom_log is not None:
                oom_log.append({
                    "step": step, "batch_nodes": n_nodes, "batch_edges": n_edges
                })

    # Flush any remaining accumulated gradients
    if n > 0 and (len(loader) % accum_steps != 0):
        try:
            if scaler is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        optimizer.zero_grad()

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device,
             threshold=0.35, find_optimal=False):
    model.eval()
    total_loss = 0.0; n = 0
    all_labels, all_preds, all_probs = [], [], []

    for batch in loader:
        batch  = move_batch(batch, device)
        y      = get_labels(batch)
        # Always run eval in FP32 for numerical stability
        with torch.amp.autocast(device_type="cuda", enabled=False):
            logits = model(batch).float()
        loss   = criterion(logits, y)
        total_loss += loss.item() * y.size(0); n += y.size(0)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = (probs >= threshold).astype(int)
        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())
        all_labels.extend(y.cpu().numpy().tolist())

    if find_optimal:
        best_f1, best_t = -1, threshold
        for t in np.arange(0.05, 0.96, 0.05):
            tp = (np.array(all_probs) >= t).astype(int)
            f  = f1_score(all_labels, tp, zero_division=0)
            if f > best_f1:
                best_f1, best_t = f, t
        threshold = float(best_t)
        all_preds = (np.array(all_probs) >= threshold).astype(int).tolist()

    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, zero_division=0)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec  = recall_score(all_labels, all_preds, zero_division=0)
    try:    auc = roc_auc_score(all_labels, all_probs)
    except: auc = float("nan")
    try:    cm  = confusion_matrix(all_labels, all_preds).tolist()
    except: cm  = []
    return {"loss": total_loss/max(n,1), "acc": acc, "f1": f1,
            "precision": prec, "recall": rec, "auc": auc,
            "confusion_matrix": cm, "threshold_used": threshold,
            "probs": all_probs, "labels": all_labels}


def fmt(m):
    return (f"loss={m['loss']:.4f}  acc={m['acc']:.4f}  f1={m['f1']:.4f}  "
            f"prec={m['precision']:.4f}  rec={m['recall']:.4f}  "
            f"auc={m['auc']:.4f}  thr={m['threshold_used']:.2f}")


# ============================================================================
# 5.  OUTPUT SAVING
# ============================================================================

def save_all_outputs(name, best_state, best_val_f1,
                     test_m, history, run_dir, total_train_time):
    lnames = ["benign", "attack"]

    # 1. Best-model checkpoint
    ckpt = os.path.join(run_dir, f"{name}_best.pt")
    torch.save({"model_name": name, "model_state": best_state,
                "test_metrics": {k: v for k, v in test_m.items()
                                 if k not in ("probs","labels")},
                "history": history}, ckpt)
    print(f"  Checkpoint            -> {ckpt}")

    # 2. Full metrics JSON
    mpath = os.path.join(run_dir, f"{name}_metrics.json")
    with open(mpath, "w") as f:
        json.dump({"model": name, "best_val_f1": best_val_f1,
                   "total_train_time_s": total_train_time,
                   "test_metrics": {k: v for k, v in test_m.items()
                                    if k not in ("probs","labels","oom_log")},
                   "total_oom_skipped": test_m.get("total_oom_skipped", 0),
                   "oom_log":           test_m.get("oom_log", []),
                   "history": history}, f, indent=2, default=str)
    print(f"  Metrics JSON          -> {mpath}")

    cm = test_m.get("confusion_matrix", [])

    # 3. Confusion matrix text
    if cm:
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        lines = [
            f"{name.upper()} Confusion Matrix  (test set)",
            "rows = true label    cols = predicted", "",
            "              " + "  ".join(f"{l:>8}" for l in lnames),
        ]
        for i, row in enumerate(cm):
            lines.append(f"  true {lnames[i]:>6}:  " +
                         "  ".join(f"{v:>8}" for v in row))
        lines += ["",
            f"  TP (attacks caught) : {tp}",
            f"  FP (false alarms)   : {fp}",
            f"  FN (missed attacks) : {fn}",
            f"  TN (clean benign)   : {tn}", "",
            f"  Precision  : {test_m['precision']:.4f}",
            f"  Recall     : {test_m['recall']:.4f}",
            f"  F1         : {test_m['f1']:.4f}",
            f"  AUC-ROC    : {test_m['auc']:.4f}",
            f"  Accuracy   : {test_m['acc']:.4f}", "",
            f"  Total training time : {total_train_time:.1f}s "
            f"({total_train_time/60:.1f} min)",
        ]
        txt = os.path.join(run_dir, f"{name}_confusion_matrix.txt")
        with open(txt, "w") as f: f.write("\n".join(lines))
        print(f"  Confusion matrix txt  -> {txt}")

    if HAS_MPL:
        # 4. Confusion matrix heatmap
        if cm:
            fig, ax = plt.subplots(figsize=(5, 4))
            im  = ax.imshow(np.array(cm), cmap="Blues", interpolation="nearest")
            plt.colorbar(im, ax=ax)
            ax.set_xticks([0,1]); ax.set_yticks([0,1])
            ax.set_xticklabels(lnames); ax.set_yticklabels(lnames)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_title(f"{name.upper()} — Confusion Matrix")
            thresh = np.array(cm).max() / 2
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                            color="white" if cm[i][j] > thresh else "black",
                            fontsize=14, fontweight="bold")
            plt.tight_layout()
            png = os.path.join(run_dir, f"{name}_confusion_matrix.png")
            fig.savefig(png, dpi=150); plt.close(fig)
            print(f"  Confusion matrix png  -> {png}")

        # 5. ROC curve
        probs  = test_m.get("probs", [])
        labels = test_m.get("labels", [])
        if probs and labels:
            try:
                fpr, tpr, _ = roc_curve(labels, probs)
                fig, ax = plt.subplots(figsize=(5, 5))
                ax.plot(fpr, tpr, lw=2, label=f"AUC = {test_m['auc']:.4f}")
                ax.plot([0,1],[0,1],"k--",lw=1)
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title(f"{name.upper()} — ROC Curve (test set)")
                ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
                plt.tight_layout()
                roc = os.path.join(run_dir, f"{name}_roc_curve.png")
                fig.savefig(roc, dpi=150); plt.close(fig)
                print(f"  ROC curve             -> {roc}")
            except Exception as e:
                print(f"  [WARN] ROC curve: {e}")

        # 6. Training curves (2×3 panel)
        if history:
            ep  = [h["epoch"] for h in history]
            fig, axes = plt.subplots(2, 3, figsize=(16, 9))
            fig.suptitle(f"{name.upper()} — Training Curves (v6)", fontsize=14)

            axes[0,0].plot(ep, [h["train_loss"] for h in history], label="train")
            axes[0,0].plot(ep, [h["val_loss"]   for h in history], label="val")
            axes[0,0].set_title("Loss"); axes[0,0].legend()

            axes[0,1].plot(ep, [h["val_f1"]  for h in history], label="F1")
            axes[0,1].plot(ep, [h["val_auc"] for h in history], label="AUC")
            axes[0,1].set_title("F1 & AUC"); axes[0,1].legend()

            axes[0,2].plot(ep, [h["val_acc"] for h in history], label="accuracy")
            axes[0,2].axhline(0.98, color="r", linestyle="--", alpha=0.5, label="98% target")
            axes[0,2].set_title("Accuracy"); axes[0,2].legend()

            axes[1,0].plot(ep, [h["val_precision"] for h in history], label="precision")
            axes[1,0].plot(ep, [h["val_recall"]    for h in history], label="recall")
            axes[1,0].set_title("Precision & Recall"); axes[1,0].legend()

            axes[1,1].plot(ep, [h["train_time_s"] for h in history], label="train/epoch")
            axes[1,1].plot(ep, [h["val_time_s"]   for h in history], label="val/epoch")
            axes[1,1].set_title("Epoch Time (s)"); axes[1,1].legend()

            axes[1,2].plot(ep, [h["lr"] for h in history])
            axes[1,2].set_title("Learning Rate"); axes[1,2].set_yscale("log")

            for ax in axes.flat:
                ax.set_xlabel("Epoch"); ax.grid(True, alpha=0.3)
            plt.tight_layout()
            cp = os.path.join(run_dir, f"{name}_training_curves.png")
            fig.savefig(cp, dpi=150); plt.close(fig)
            print(f"  Training curves       -> {cp}")


# ============================================================================
# 6.  MAIN TRAINING LOOP
# ============================================================================

def build_model(name, args):
    kw = dict(in_feats=NUM_NODE_FEATS, hidden=args.hidden,
              num_classes=2, dropout=args.dropout, num_layers=args.num_layers,
              num_bases=args.rgcn_bases)
    if name == "rgcn":
        return RGCN(**kw)
    elif name == "gat":
        return GAT(**kw, heads=args.gat_heads)
    elif name in HYBRID_SEQUENCES or name.startswith("hybrid") or all(c in "RGrg" for c in name):
        seq = HYBRID_SEQUENCES.get(name, args.sequence)
        print(f"  Sequence: {' -> '.join(list(seq.upper()))}  ({len(seq)} layers)")
        return FlexHybrid(**kw, sequence=seq, heads=args.gat_heads)
    else:
        raise ValueError(f"Unknown model: {name}")


def train_model(name, train_recs, val_recs, test_recs, args, device, run_dir):
    print(f"\n{'='*64}")
    print(f"  Training: {name.upper()}")
    print(f"{'='*64}")

    model    = build_model(name, args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")

    # FP16 scaler — only when CUDA is available
    use_fp16 = torch.cuda.is_available() and args.fp16
    scaler   = torch.amp.GradScaler("cuda") if use_fp16 else None
    if use_fp16:
        print(f"  FP16 mixed precision: ENABLED (GTX 1650 mode)")
    else:
        print(f"  FP16 mixed precision: disabled (CPU or --no-fp16)")

    eff_batch = args.batch_size * args.accum_steps
    print(f"  Effective batch size: {eff_batch} "
          f"(batch={args.batch_size} × accum={args.accum_steps})")

    tg(f"🚀 <b>Training started (v6)</b>\n"
       f"Model: {name.upper()} ({n_params:,} params)\n"
       f"Batch: {eff_batch} | Hidden: {args.hidden} | Loss: {args.loss}\n"
       f"FP16: {use_fp16} | RGCN bases: {args.rgcn_bases}\n"
       f"Train: {len(train_recs)} | Val: {len(val_recs)} | Test: {len(test_recs)}")

    train_loader = make_loader(train_recs, args.batch_size, True,  args.num_workers)
    val_loader   = make_loader(val_recs,   args.batch_size, False, args.num_workers)
    test_loader  = make_loader(test_recs,  args.batch_size, False, args.num_workers)

    cw = get_class_weights(train_recs, device)
    if args.loss == "focal":
        criterion = FocalLoss(alpha=cw, gamma=args.focal_gamma)
        print(f"[INFO] Loss: FocalLoss (gamma={args.focal_gamma})")
    else:
        criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
        print(f"[INFO] Loss: CrossEntropyLoss (weighted + label smoothing)")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # T_0=20 gives the model more time before first restart (was T_0=10 in v2)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)

    best_val_f1      = -1.0
    best_state       = None
    history          = []
    patience_cnt     = 0
    total_train_time = 0.0
    start_epoch      = 1
    best_threshold   = args.threshold

    # ── RESUME ────────────────────────────────────────────────────────────────
    resume_ckpt = None
    if args.resume:
        rpath = Path(args.resume)
        if rpath.is_dir():
            candidates = sorted(rpath.glob("*_resume.pt")) + sorted(rpath.glob("*_best.pt"))
            if candidates:
                resume_ckpt = candidates[-1]
        elif rpath.suffix == ".pt":
            resume_ckpt = rpath
        if resume_ckpt and resume_ckpt.exists():
            print(f"[RESUME] Loading checkpoint: {resume_ckpt}")
            ckpt = torch.load(resume_ckpt, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            if scaler and ckpt.get("scaler_state"):
                scaler.load_state_dict(ckpt["scaler_state"])
            best_val_f1      = ckpt.get("best_val_f1", -1.0)
            best_state       = ckpt.get("best_model_state", None)
            history          = ckpt.get("history", [])
            patience_cnt     = ckpt.get("patience_cnt", 0)
            total_train_time = ckpt.get("total_train_time", 0.0)
            best_threshold   = ckpt.get("best_threshold", args.threshold)
            oom_log          = ckpt.get("oom_log", [])
            total_oom        = len(oom_log)
            start_epoch      = ckpt.get("epoch", 0) + 1
            print(f"[RESUME] Resuming from epoch {start_epoch}  "
                  f"(best val F1: {best_val_f1:.4f}  prior OOM events: {total_oom})")
        else:
            print(f"[WARN] --resume given but no checkpoint found at {args.resume}")

    # ── OOM event log — accumulates across all epochs ─────────────────────────
    oom_log      = []   # list of {epoch, step, batch_nodes, batch_edges}
    total_oom    = 0

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_oom = []   # OOM events this epoch only
        t0        = time.time()
        tr_loss   = train_epoch(model, train_loader, optimizer, criterion,
                                device, scaler,
                                accum_steps=args.accum_steps,
                                oom_log=epoch_oom)
        t_train = time.time() - t0
        total_train_time += t_train

        # Tag each OOM event with the current epoch and accumulate
        for ev in epoch_oom:
            ev["epoch"] = epoch
        oom_log.extend(epoch_oom)
        total_oom += len(epoch_oom)
        if epoch_oom:
            print(f"  [OOM] {len(epoch_oom)} batch(es) skipped this epoch  "
                  f"(total so far: {total_oom})")

        t1    = time.time()
        val_m = evaluate(model, val_loader, criterion, device,
                         threshold=args.threshold, find_optimal=True)
        best_threshold = val_m["threshold_used"]
        t_val = time.time() - t1

        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step(epoch)

        log_this = (epoch % args.log_every == 0)
        if log_this:
            print(f"\n  Epoch {epoch:03d}/{args.epochs}  "
                  f"train={t_train:.0f}s  val={t_val:.0f}s  "
                  f"lr={lr_now:.2e}  train_loss={tr_loss:.4f}"
                  + (f"  oom_skipped={len(epoch_oom)}" if epoch_oom else ""))
            print(f"  [val]  {fmt(val_m)}")

        history.append({
            "epoch":         epoch,
            "train_loss":    tr_loss,
            "val_loss":      val_m["loss"],
            "val_acc":       val_m["acc"],
            "val_f1":        val_m["f1"],
            "val_precision": val_m["precision"],
            "val_recall":    val_m["recall"],
            "val_auc":       val_m["auc"],
            "lr":            lr_now,
            "train_time_s":  t_train,
            "val_time_s":    t_val,
            "oom_skipped":   len(epoch_oom),  # 0 when no OOM this epoch
        })

        if val_m["f1"] > best_val_f1 + 1e-6:
            best_val_f1  = val_m["f1"]
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
            print(f"  ✓ New best val F1: {best_val_f1:.4f}  "
                  f"(acc={val_m['acc']:.4f}  auc={val_m['auc']:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"\n  [INFO] Early stopping at epoch {epoch} "
                      f"(no improvement for {args.patience} epochs)")
                break

        # Stop immediately if perfect val score reached
        if val_m["f1"] >= 1.0 and val_m["acc"] >= 1.0:
            print(f"\n  [INFO] Perfect val score (F1=1.0, ACC=1.0) reached at epoch {epoch} — stopping early.")
            break

        # ── Save resume checkpoint ──────────────────────────────────────────
        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(run_dir, f"{name}_resume.pt")
            ckpt_data = {
                "epoch":            epoch,
                "model_state":      model.state_dict(),
                "optimizer_state":  optimizer.state_dict(),
                "scheduler_state":  scheduler.state_dict(),
                "best_val_f1":      best_val_f1,
                "best_model_state": best_state,
                "best_threshold":   best_threshold,
                "history":          history,
                "patience_cnt":     patience_cnt,
                "total_train_time": total_train_time,
                "oom_log":          oom_log,
                "args":             vars(args),
            }
            if scaler:
                ckpt_data["scaler_state"] = scaler.state_dict()
            torch.save(ckpt_data, ckpt_path)
            if log_this:
                print(f"  [CKPT] Saved resume checkpoint -> {ckpt_path}")

        # ── Live progress JSON ──────────────────────────────────────────────
        improved = val_m["f1"] >= best_val_f1
        eta_h    = (t_train * (args.epochs - epoch)) / 3600
        star     = "⭐ NEW BEST! " if improved else ""
        pat_bar  = "▓" * patience_cnt + "░" * (args.patience - patience_cnt)
        tg(f"{star}📊 <b>Epoch {epoch}/{args.epochs}</b>\n"
           f"F1: <b>{val_m['f1']:.4f}</b>  AUC: {val_m['auc']:.4f}\n"
           f"Acc: {val_m['acc']:.4f}  Threshold: {val_m['threshold_used']:.2f}\n"
           f"Best F1: {best_val_f1:.4f}\n"
           f"Patience: [{pat_bar}] {patience_cnt}/{args.patience}\n"
           f"ETA: ~{eta_h:.1f}h  |  LR: {lr_now:.1e}")

        progress = {
            "model": name, "epoch": epoch, "total_epochs": args.epochs,
            "best_val_f1": round(best_val_f1, 4),
            "val_f1":      round(val_m["f1"], 4),
            "val_acc":     round(val_m["acc"], 4),
            "val_auc":     round(val_m["auc"], 4),
            "val_prec":    round(val_m["precision"], 4),
            "val_rec":     round(val_m["recall"], 4),
            "val_loss":    round(val_m["loss"], 4),
            "train_loss":  round(tr_loss, 4),
            "threshold":   round(best_threshold, 2),
            "patience_cnt": patience_cnt, "patience_max": args.patience,
            "lr": lr_now, "train_time_s": round(t_train, 1),
            "total_time_s": round(total_train_time, 1),
            "oom_this_epoch": len(epoch_oom),
            "oom_total":      total_oom,
            "oom_log":        oom_log[-20:],  # last 20 events to keep file small
            "history": history[-20:],
            "status": "training",
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(run_dir, "progress.json"), "w") as f:
            json.dump(progress, f, indent=2)

    # ── Test evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    t2     = time.time()
    test_m = evaluate(model, test_loader, criterion, device,
                      threshold=best_threshold, find_optimal=False)
    t_test = time.time() - t2
    test_m["test_time_s"]        = t_test
    test_m["total_train_time_s"] = total_train_time
    test_m["total_oom_skipped"]  = total_oom
    test_m["oom_log"]            = oom_log

    print(f"\n  {'='*60}")
    print(f"  {name.upper()} — TEST RESULTS  (best val F1={best_val_f1:.4f}  "
          f"threshold={best_threshold:.2f})")
    print(f"  {fmt(test_m)}")
    cm = test_m.get("confusion_matrix", [[0,0],[0,0]])
    tn = cm[0][0]; fp = cm[0][1]; fn = cm[1][0]; tp = cm[1][1]
    tg(f"🏁 <b>Training Complete! (v6)</b>\n"
       f"Model: {name.upper()}\n"
       f"━━━━━━━━━━━━━━━━━━━━\n"
       f"ACC:  {test_m['acc']:.4f}\n"
       f"F1:   {test_m['f1']:.4f}\n"
       f"AUC:  {test_m['auc']:.4f}\n"
       f"Prec: {test_m['precision']:.4f}\n"
       f"Rec:  {test_m['recall']:.4f}\n"
       f"━━━━━━━━━━━━━━━━━━━━\n"
       f"Confusion Matrix:\n"
       f"TN:{tn} FP:{fp}\n"
       f"FN:{fn} TP:{tp}")
    print(f"  test_time={t_test:.1f}s   total_train={total_train_time:.1f}s "
          f"({total_train_time/60:.1f} min)")
    lnames = ["benign","attack"]
    print(f"  Confusion matrix:")
    print("               " + "  ".join(f"{l:>8}" for l in lnames))
    for i, row in enumerate(cm):
        print(f"  true {lnames[i]:>6}:  " + "  ".join(f"{v:>8}" for v in row))
    print(f"  {'='*60}")

    save_all_outputs(name, best_state, best_val_f1,
                     test_m, history, run_dir, total_train_time)

    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    return {k: v for k, v in test_m.items() if k not in ("probs","labels")}


# ============================================================================
# 7.  ENTRY POINT
# ============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="DARPA E3 provenance GNN trainer — v6 (GTX 1650 optimized)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--graphs-dir",   required=True,
                    help="Path to directory produced by build_provenance_graphs_v6.py")
    ap.add_argument("--output-dir",   default="./runs")
    ap.add_argument("--model",
                    choices=["rgcn","gat","hybrid","hybrid4","hybrid5","both","all"],
                    default="hybrid5")
    ap.add_argument("--sequence",     default="RRGRR",
                    help="Custom R/G sequence, e.g. RGRG")
    ap.add_argument("--hidden",       type=int,   default=128)
    ap.add_argument("--num-layers",   type=int,   default=3)
    ap.add_argument("--rgcn-bases",   type=int,   default=4,
                    help="RGCN basis decomposition (4 > 2, better for 32 edge types)")
    ap.add_argument("--gat-heads",    type=int,   default=4)
    ap.add_argument("--dropout",      type=float, default=0.3)
    ap.add_argument("--epochs",       type=int,   default=150)
    ap.add_argument("--lr",           type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size",   type=int,   default=4)
    ap.add_argument("--accum-steps",  type=int,   default=1,
                    help="Gradient accumulation steps. "
                         "Effective batch = batch_size * accum_steps. "
                         "Use --batch-size 2 --accum-steps 2 if OOM.")
    ap.add_argument("--patience",     type=int,   default=25)
    ap.add_argument("--threshold",    type=float, default=0.35,
                    help="Initial decision threshold (tuned each epoch on val)")
    ap.add_argument("--loss",         default="focal",
                    choices=["focal","ce"])
    ap.add_argument("--focal-gamma",  type=float, default=2.0)
    ap.add_argument("--fp16",         action="store_true", default=True,
                    help="Use FP16 mixed precision (default: on when CUDA available)")
    ap.add_argument("--no-fp16",      dest="fp16", action="store_false",
                    help="Disable FP16 mixed precision")
    ap.add_argument("--resume",       default=None)
    ap.add_argument("--save-every",   type=int,   default=1)
    ap.add_argument("--log-every",    type=int,   default=1)
    ap.add_argument("--val-ratio",    type=float, default=0.15)
    ap.add_argument("--test-ratio",   type=float, default=0.10)
    ap.add_argument("--max-graphs",   type=int,   default=0)
    ap.add_argument("--num-workers",  type=int,   default=0)
    ap.add_argument("--seed",         type=int,   default=42)
    ap.add_argument("--device",       default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"[INFO] Device: {device}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}  "
              f"VRAM: {torch.cuda.get_device_properties(0).total_memory // 1024**2} MB")

    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, f"{args.model}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"[INFO] Run directory: {run_dir}")

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    all_records = discover_graphs(args.graphs_dir, max_graphs=args.max_graphs)
    if not all_records:
        print("[ERROR] No graphs found."); return

    train_recs, val_recs, test_recs = stratified_split(
        all_records, val_ratio=args.val_ratio,
        test_ratio=args.test_ratio, seed=args.seed)

    eff_batch = args.batch_size * args.accum_steps
    print(f"[INFO] Effective batch size: {eff_batch}  "
          f"(batch={args.batch_size} × accum={args.accum_steps})")

    models_to_run = {
        "both": ["gat", "rgcn"],
        "all":  ["gat", "hybrid", "hybrid4", "hybrid5", "rgcn"],
    }.get(args.model, [args.model])

    results   = {}
    run_start = time.time()
    for m in models_to_run:
        results[m] = train_model(m, train_recs, val_recs, test_recs,
                                 args, device, run_dir)

    total_wall = time.time() - run_start

    print(f"\n{'='*72}")
    print(f"  FINAL SUMMARY  —  {run_dir}")
    print(f"{'='*72}")
    print(f"  {'MODEL':<10} {'ACC':>7} {'F1':>7} {'AUC':>7} "
          f"{'PREC':>7} {'REC':>7} {'TRAIN_MIN':>10}")
    print(f"  {'-'*66}")
    for m, mt in results.items():
        tt = mt.get("total_train_time_s", 0)
        print(f"  {m.upper():<10} "
              f"{mt['acc']:>7.4f} {mt['f1']:>7.4f} {mt['auc']:>7.4f} "
              f"{mt['precision']:>7.4f} {mt['recall']:>7.4f} "
              f"{tt/60:>9.1f}m")
    print(f"{'='*72}")
    print(f"  Total wall time: {total_wall/60:.1f} min")

    summary = os.path.join(run_dir, "results_summary.json")
    with open(summary, "w") as f:
        json.dump({"run_dir": run_dir, "timestamp": ts,
                   "args": vars(args), "total_time_s": total_wall,
                   "results": results}, f, indent=2, default=str)
    print(f"[INFO] Summary -> {summary}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    import torch.multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
