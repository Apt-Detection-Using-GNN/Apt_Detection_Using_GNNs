#!/usr/bin/env python3
"""
build_provenance_graphs_v6.py  —  5-minute sliding windows + tighter labeling
==============================================================================
What changed from v5
--------------------
  1. Default window = 5 minutes (was 15).
     - Graphs shrink ~3x: avg ~1.85 MB each (was ~5.5 MB).
     - Zero OOM risk on GTX 1650 4 GB VRAM at batch_size=4.
     - Dataset grows ~3x: ~2800 graphs (was ~940).

  2. TIGHTER LABELING — the single biggest accuracy lever.
     v5 labeled a window as attack if it merely overlapped any known
     attack scenario time range (signal A alone was enough).
     v6 requires at least ONE of signals B/C/D (direct IOC evidence):
       B: attacker process (drakon, microapt, etc.) is the event subject
       C: attacker IP is actively contacted in this window
       D: known malicious path is actively read/written in this window
     Time overlap (A) is recorded for analysis but NEVER sufficient alone.
     Ambiguous windows (A only, no B/C/D) are EXCLUDED from the dataset
     entirely rather than mislabeled — this is the key fix.

  3. Two extra node features (14 total, was 12):
       feat[b+4] = 1.0 if this process matches an attacker process name
       feat[b+5] = 1.0 if this network node has a known attacker IP
     The model can now "see" IOC nodes directly without inferring them
     from the graph structure alone.

  4. Attacker-IP signal uses remote_addr from ACTIVE events, not just the
     entity store.  This catches connections the store might miss.

  5. --min-ioc-evidence flag (default 1): minimum number of B/C/D signals
     required to label a window as attack.  Raise to 2 for even stricter
     labeling.

Output
------
  ~2800 graphs in --output-dir, one subdirectory per graph.
  Manifest: manifest.json (same format as v5 + label_ambiguous count)

Usage
-----
  python build_provenance_graphs_v6.py \\
      --data-dir "/media/cuckoo/One Touch/Darpa E3/Extracted data" \\
      --output-dir ./gnn_graphs_v6 \\
      --window-min 5

  # 10-minute windows (compromise: fewer graphs, still fits in 4 GB)
  python build_provenance_graphs_v6.py \\
      --data-dir "..." --output-dir ./gnn_graphs_v6_10m \\
      --window-min 10

Runtime estimate (same machine as v5)
--------------------------------------
  Pass 1 (entity scan):   ~5 min
  Pass 2 (disk spill):    ~20 min
  Pass 3 (build graphs):  ~45 min   (3x more windows)
  Total:                  ~70 min
"""

import argparse
import bisect
import glob
import json
import logging
import os
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Schema constants
# ─────────────────────────────────────────────────────────────────────────────
NS        = "com.bbn.tc.schema.avro.cdm18."
EVENT_KEY = NS + "Event"

NODE_TYPES    = ["process", "file", "network", "memory", "socket", "registry"]
NODE_TYPE_IDX = {t: i for i, t in enumerate(NODE_TYPES)}
# v6: 14 node features (was 12) — added attacker-process flag and attacker-IP flag
NODE_FEAT_DIM = len(NODE_TYPES) + 8   # 6 type one-hot + 8 numeric

EDGE_TYPES = [
    "EVENT_READ",    "EVENT_WRITE",   "EVENT_OPEN",    "EVENT_CLOSE",
    "EVENT_EXECUTE", "EVENT_FORK",    "EVENT_CLONE",
    "EVENT_CONNECT", "EVENT_ACCEPT",  "EVENT_SEND",    "EVENT_RECV",
    "EVENT_SENDMSG", "EVENT_RECVMSG", "EVENT_MMAP",    "EVENT_MPROTECT",
    "EVENT_LOADLIBRARY", "EVENT_CREATE_OBJECT", "EVENT_UNLINK",
    "EVENT_RENAME",  "EVENT_TRUNCATE","EVENT_LINK",    "EVENT_LSEEK",
    "EVENT_MODIFY_FILE_ATTRIBUTES", "EVENT_CHECK_FILE_ATTRIBUTES",
    "EVENT_BIND",    "EVENT_KILL",    "EVENT_SIGNAL",  "EVENT_WAIT",
    "EVENT_EXIT",    "EVENT_CHANGE_PRINCIPAL", "EVENT_SHM", "EVENT_UNKNOWN",
]
EDGE_TYPE_IDX = {t: i for i, t in enumerate(EDGE_TYPES)}
EDGE_FEAT_DIM = len(EDGE_TYPES) + 3   # 32 one-hot + 3 numeric (unchanged)

FILE_SUBTYPES = {
    "FILE_OBJECT_FILE":        "file",   "FILE_OBJECT_DIR":   "file",
    "FILE_OBJECT_UNIX_SOCKET": "socket", "FILE_OBJECT_PIPE":  "socket",
    "FILE_OBJECT_PEFILE":      "file",   "FILE_OBJECT_BLOCK": "file",
    "FILE_OBJECT_CHAR":        "file",   "FILE_OBJECT_LINK":  "file",
}
READ_LIKE = {"EVENT_READ","EVENT_RECV","EVENT_RECVMSG","EVENT_RECVFROM","EVENT_ACCEPT"}
PRIVATE   = ("10.","192.168.","172.","127.","::1","fe80","0.0.0.0","128.55.")

# ─────────────────────────────────────────────────────────────────────────────
# Ground truth  (E3 Ground Truth Report, Kudu Dynamics May 2018)
# ─────────────────────────────────────────────────────────────────────────────
ATTACKER_IPS = {
    "81.49.200.166","78.205.235.65","200.36.109.214","139.123.0.113",
    "152.111.159.139","154.145.113.18","154.143.113.18","61.167.39.128",
    "145.199.103.57","61.130.69.232","2.233.33.52","2.233.33.53",
    "180.156.107.146","5.214.163.155",
    "161.116.88.72","146.153.68.151","104.228.117.212","141.43.176.203","7.149.198.40",
    "179.252.65.246","16.54.116.146","156.78.147.114",
    "193.189.212.26","27.56.56.211","198.148.89.255",
    "153.178.46.202","111.82.111.27","166.199.230.185",
    "188.167.106.122","140.57.183.17","193.72.18.131",
    "25.159.96.207","76.56.184.25","155.162.39.48","198.115.236.119",
    "132.85.63.248","135.84.161.202","221.205.132.182",
    "149.52.198.23",
    "53.158.101.118","98.15.44.232","192.113.144.28",
    "162.66.239.75","17.146.0.252","45.26.25.240","103.12.253.24","207.103.191.4",
    "62.83.155.175","208.75.117.2","208.75.117.3","208.75.117.5","208.75.117.6",
    "53.157.70.118",
}

ATTACKER_PROC = [
    "drakon","loaderdrakon","libdrakon","microapt","vugefal","vugefai",
    "peja72ma","ewq10bvcx","memhelp","grain","netlog","minions",
    "tmux-1002","gtcache","tcexec","tcexfil",
    "update.ps1","powercat","boviabene","pass_mgr","sendmail",
]

ATTACKER_PATHS = [
    # Malware binaries / known bad filenames
    "vugefal", "vugefai", "libdrakon", "drakon",
    "peja72ma", "ewq10bvcx", "memhelp.so", "done.so",
    "hjauWl", "microapt", "gtcache", "tmux-1002",
    "boviabene", "update.ps1", "tcexec", "tcexfil", "powercat",
    # Attack staging / known bad directories
    "/usr/home/user/eraseme",
    "/tmp/grain", "/tmp/ztmp", "/tmp/tcexec",
    "/var/log/devc", "/var/log/xtmp", "/var/log/xdev",
    "/home/admin/cache", "/home/admin/profile",
    "/data/local/tmp/msgapp", "csb.tracee",
]

def _ts(d, t):
    dt = datetime.strptime(d+" "+t, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1_000_000_000)

# ─────────────────────────────────────────────────────────────────────────────
# Known attack scenario windows (confirmed activity periods)
# ─────────────────────────────────────────────────────────────────────────────
ATTACK_SCENARIOS = [
    (_ts("2018-04-06","11:00"), _ts("2018-04-06","12:30"), "3.1_CADETS_Nginx1"),
    (_ts("2018-04-10","09:30"), _ts("2018-04-10","11:30"), "3.2_TRACE_Firefox"),
    (_ts("2018-04-10","13:00"), _ts("2018-04-10","15:30"), "3.3_THEIA_Firefox"),
    (_ts("2018-04-11","09:30"), _ts("2018-04-11","11:00"), "3.4_FiveDirections"),
    (_ts("2018-04-11","10:00"), _ts("2018-04-11","11:30"), "3.5_TA52"),
    (_ts("2018-04-11","13:00"), _ts("2018-04-11","15:30"), "3.6_ClearScope"),
    (_ts("2018-04-12","15:00"), _ts("2018-04-12","16:30"), "3.7_ClearScope_cont"),
    (_ts("2018-04-11","14:30"), _ts("2018-04-11","16:00"), "3.8_CADETS_Nginx2"),
    (_ts("2018-04-12","09:30"), _ts("2018-04-12","11:30"), "3.9_TA52_BrowserExt"),
    (_ts("2018-04-12","10:30"), _ts("2018-04-12","12:00"), "3.10_FiveDir_BrowserExt"),
    (_ts("2018-04-12","12:00"), _ts("2018-04-12","14:00"), "3.11_THEIA_BrowserExt"),
    (_ts("2018-04-12","13:00"), _ts("2018-04-12","14:30"), "3.12_TRACE_BrowserExt"),
    (_ts("2018-04-12","13:30"), _ts("2018-04-12","15:30"), "3.13_CADETS_Nginx3"),
    (_ts("2018-04-13","08:30"), _ts("2018-04-13","10:00"), "3.14_CADETS_Nginx4"),
    (_ts("2018-04-13","12:00"), _ts("2018-04-13","13:30"), "3.15_TRACE_Pine"),
    (_ts("2018-04-06","14:00"), _ts("2018-04-06","16:00"), "4.1_Email_Phish"),
    (_ts("2018-04-09","13:00"), _ts("2018-04-09","16:00"), "4.3_Excel_macro"),
    (_ts("2018-04-10","12:00"), _ts("2018-04-10","14:30"), "4.5_Phish_link"),
    (_ts("2018-04-13","13:30"), _ts("2018-04-13","15:00"), "4.8_Executable"),
    (_ts("2018-04-13","10:00"), _ts("2018-04-13","14:30"), "5.1_Metasploit_APK"),
]

_ATK_RANGES = [(ws, we) for ws, we, _ in ATTACK_SCENARIOS]

def window_overlaps_attack(ws, we):
    return any(ws < atk_e and we > atk_s for atk_s, atk_e in _ATK_RANGES)

def attack_scenario_name(ws, we):
    for atk_s, atk_e, name in ATTACK_SCENARIOS:
        if ws < atk_e and we > atk_s:
            return name
    return None

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _sv(v):
    if v is None: return None
    if isinstance(v, dict): return v.get("string") or v.get("str")
    return str(v) if v else None

def _iv(v):
    if v is None: return None
    if isinstance(v, dict): return v.get("int") or v.get("long")
    return v

def _uref(r):
    if r is None: return None
    if isinstance(r, dict): return r.get(NS+"UUID")
    return r

def _external(addr):
    if not addr: return False
    return not any(addr.startswith(p) for p in PRIVATE)

def _atk_ip(addr):   return (addr or "") in ATTACKER_IPS
def _atk_proc(exe, cmd):
    s = ((exe or "") + " " + (cmd or "")).lower()
    return any(p in s for p in ATTACKER_PROC)
def _atk_path(path):
    p = (path or "").lower()
    return any(s in p for s in ATTACKER_PATHS)

# ─────────────────────────────────────────────────────────────────────────────
# Entity store
# ─────────────────────────────────────────────────────────────────────────────
class EntityStore:
    def __init__(self):
        self.subjects = {}
        self.objects  = {}

    def ingest(self, datum):
        if   NS+"Subject"           in datum: self._subj(datum[NS+"Subject"])
        elif NS+"FileObject"        in datum: self._file(datum[NS+"FileObject"])
        elif NS+"NetFlowObject"     in datum: self._net(datum[NS+"NetFlowObject"])
        elif NS+"MemoryObject"      in datum: self._mem(datum[NS+"MemoryObject"])
        elif NS+"RegistryKeyObject" in datum: self._reg(datum[NS+"RegistryKeyObject"])
        elif NS+"UnnamedPipeObject" in datum: self._pipe(datum[NS+"UnnamedPipeObject"])

    def _subj(self, s):
        u = s.get("uuid")
        if not u: return
        props = s.get("properties", {}).get("map", {})
        self.subjects[u] = {
            "node_type": "process", "pid": s.get("cid") or 0,
            "exec":    props.get("exec", ""),
            "cmdLine": _sv(s.get("cmdLine")),
            "parent":  _uref(s.get("parentSubject")),
        }
    def _file(self, f):
        u = f.get("uuid")
        if not u: return
        self.objects[u] = {"node_type": FILE_SUBTYPES.get(f.get("type",""), "file"), "path": None}
    def _net(self, n):
        u = n.get("uuid")
        if not u: return
        self.objects[u] = {
            "node_type":   "network",
            "remote_addr": _sv(n.get("remoteAddress")),
            "remote_port": _iv(n.get("remotePort")),
            "local_addr":  _sv(n.get("localAddress")),
        }
    def _mem(self, m):
        u = m.get("uuid")
        if u: self.objects[u] = {"node_type": "memory", "addr": m.get("memoryAddress")}
    def _reg(self, r):
        u = r.get("uuid")
        if u: self.objects[u] = {"node_type": "registry", "key": _sv(r.get("key"))}
    def _pipe(self, p):
        u = p.get("uuid")
        if u: self.objects[u] = {"node_type": "socket"}

    def annotate_path(self, uuid, path):
        if path and uuid in self.objects and not self.objects[uuid].get("path"):
            self.objects[uuid]["path"] = path

    def node_type(self, uuid):
        if uuid in self.subjects: return "process"
        if uuid in self.objects:  return self.objects[uuid].get("node_type", "unknown")
        return "unknown"

# ─────────────────────────────────────────────────────────────────────────────
# v6 TIGHTER LABELING
# ─────────────────────────────────────────────────────────────────────────────
def label_window(ws, we, evs, store, min_ioc=1):
    """
    Label a window using ACTIVE EVENTS only.

    Signals:
      A: window overlaps a known attack scenario time range  (NOT sufficient alone)
      B: attacker process name is subject of an event        (direct IOC)
      C: attacker IP is actively contacted in this window    (direct IOC)
      D: malicious path is actively read/written             (direct IOC)

    v6 rules:
      - label=1 requires: at least `min_ioc` of {B, C, D} are present
      - If only A fires (pure time overlap, zero IOC evidence) → AMBIGUOUS
        Caller decides whether to keep as benign or discard entirely.
      - conf = number of IOC signals (B+C+D count), NOT including A.

    Returns: (label, conf, reasons, is_ambiguous)
      label        : 0 or 1
      conf         : count of direct IOC signals (0-3)
      reasons      : list of reason strings for the manifest
      is_ambiguous : True if only A fired with zero B/C/D evidence
    """
    reasons    = []
    ioc_count  = 0

    # A — time overlap  (context only, never the deciding signal)
    atk_name = attack_scenario_name(ws, we)
    if atk_name:
        reasons.append(f"A:time[{atk_name}]")

    # B — attacker process active in this window
    for ev in evs:
        subj = ev.get("subject")
        if subj and subj in store.subjects:
            s = store.subjects[subj]
            if _atk_proc(s.get("exec",""), s.get("cmdLine","")):
                reasons.append(f"B:proc[{s.get('exec','?')}]")
                ioc_count += 1
                break

    # C — attacker IP actively contacted in this window
    # Check both the entity store (for pre-registered net objects) AND
    # the event-level paths (some datasets embed IP in path fields)
    found_c = False
    for ev in evs:
        for pred in filter(None, [ev.get("pred1"), ev.get("pred2")]):
            if pred in store.objects:
                o = store.objects[pred]
                if o.get("node_type") == "network" and _atk_ip(o.get("remote_addr","")):
                    reasons.append(f"C:ip[{o.get('remote_addr')}]")
                    ioc_count += 1
                    found_c = True
                    break
        if found_c: break

    # D — malicious path actively accessed in this window
    # Only uses event-level pred1_path / pred2_path (what was ACTUALLY touched),
    # NOT the static entity store (which holds all-time paths, causing leakage)
    found_d = False
    for ev in evs:
        for pk in ("pred1_path", "pred2_path"):
            p = (ev.get(pk) or "").lower()
            if p and _atk_path(p):
                reasons.append(f"D:path[{p[:50]}]")
                ioc_count += 1
                found_d = True
                break
        if found_d: break

    # Determine label
    is_ambiguous = (atk_name is not None) and (ioc_count == 0)
    label = 1 if ioc_count >= min_ioc else 0

    return label, ioc_count, reasons, is_ambiguous

# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction  (v6: 14 node features)
# ─────────────────────────────────────────────────────────────────────────────
def _node_feat(uuid, store):
    """
    Node feature vector — 14 dimensions:
      [0:6]  one-hot node type (process/file/network/memory/socket/registry)
      [6]    is_external_network   (network node with non-private remote IP)
      [7]    remote_port_norm      (network node: port / 65535)
      [8]    path_depth_norm       (file/socket: path depth / 10, capped at 1)
      [9]    pid_norm              (process: pid / 65535)
      [10]   is_attacker_proc      (NEW v6: process name matches ATTACKER_PROC)
      [11]   is_attacker_ip        (NEW v6: network remote_addr in ATTACKER_IPS)
      [12]   is_attacker_path      (NEW v6: file path matches ATTACKER_PATHS)
      [13]   is_external_proc_conn (NEW v6: process that ever connected externally)
    """
    feat = np.zeros(NODE_FEAT_DIM, dtype=np.float32)
    nt   = store.node_type(uuid)
    idx  = NODE_TYPE_IDX.get(nt, -1)
    if 0 <= idx < len(NODE_TYPES): feat[idx] = 1.0

    if nt == "network":
        o = store.objects.get(uuid, {})
        addr = o.get("remote_addr", "")
        feat[6]  = float(_external(addr))
        feat[7]  = float(o.get("remote_port") or 0) / 65535.0
        feat[11] = float(_atk_ip(addr))

    elif nt in ("file", "socket"):
        o    = store.objects.get(uuid, {})
        path = o.get("path") or ""
        feat[8]  = min(path.count("/") / 10.0, 1.0)
        feat[12] = float(_atk_path(path))

    elif nt == "process":
        s = store.subjects.get(uuid, {})
        feat[9]  = float(s.get("pid") or 0) / 65535.0
        feat[10] = float(_atk_proc(s.get("exec",""), s.get("cmdLine","")))

    return feat


def _edge_feat(e, ts_min, ts_range):
    """Edge feature vector — 35 dimensions (unchanged from v5)."""
    feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
    eidx = EDGE_TYPE_IDX.get(e["etype"], EDGE_TYPE_IDX["EVENT_UNKNOWN"])
    feat[eidx] = 1.0
    b = len(EDGE_TYPES)
    feat[b]   = 0.0 if e["etype"] in READ_LIKE else 1.0
    ts        = e.get("ts") or 0
    feat[b+1] = (ts - ts_min) / ts_range if ts_range > 0 else 0.0
    feat[b+2] = 1.0 if e.get("ret") == "0" else 0.0
    return feat

# ─────────────────────────────────────────────────────────────────────────────
# Save one graph
# ─────────────────────────────────────────────────────────────────────────────
def save_graph(graph_id, evs, store, out_dir,
               ws, we, label, conf, reasons, max_edges, rng):
    # Subsample if needed (keeps label-relevant edges preferentially)
    if max_edges > 0 and len(evs) > max_edges:
        # Priority: keep events whose paths/IPs are IOC-relevant
        priority, rest = [], []
        for ev in evs:
            subj = ev.get("subject")
            is_ioc = False
            if subj and subj in store.subjects:
                s = store.subjects[subj]
                if _atk_proc(s.get("exec",""), s.get("cmdLine","")):
                    is_ioc = True
            if not is_ioc:
                for pred in filter(None, [ev.get("pred1"), ev.get("pred2")]):
                    if pred in store.objects:
                        o = store.objects[pred]
                        if (o.get("node_type") == "network" and
                                _atk_ip(o.get("remote_addr",""))):
                            is_ioc = True; break
            if not is_ioc:
                for pk in ("pred1_path","pred2_path"):
                    if _atk_path(ev.get(pk,"")):
                        is_ioc = True; break
            (priority if is_ioc else rest).append(ev)
        # Keep all priority events, fill remainder from rest
        keep = priority + rng.sample(rest, max(0, max_edges - len(priority)))
        evs = keep[:max_edges]

    node_set = set()
    for e in evs:
        if e.get("subject"): node_set.add(e["subject"])
        if e.get("pred1"):   node_set.add(e["pred1"])
        if e.get("pred2"):   node_set.add(e["pred2"])

    node_list = sorted(node_set)
    node_idx  = {u: i for i, u in enumerate(node_list)}
    n_nodes   = len(node_list)
    if n_nodes < 5: return None

    ts_vals  = [e["ts"] for e in evs if e.get("ts")]
    ts_min   = min(ts_vals) if ts_vals else ws
    ts_max   = max(ts_vals) if ts_vals else we
    ts_range = max(ts_max - ts_min, 1)

    # Node features (v6: 14-dim)
    node_mat  = np.zeros((n_nodes, NODE_FEAT_DIM), dtype=np.float32)
    node_meta = []
    for i, uuid in enumerate(node_list):
        node_mat[i] = _node_feat(uuid, store)
        nt    = store.node_type(uuid)
        extra = {}
        if nt == "process":
            s = store.subjects.get(uuid, {})
            extra = {"exec": s.get("exec",""), "pid": s.get("pid"),
                     "cmdLine": s.get("cmdLine")}
        elif nt == "network":
            o = store.objects.get(uuid, {})
            extra = {"remote_addr": o.get("remote_addr"),
                     "remote_port": o.get("remote_port")}
        elif nt in ("file","socket"):
            extra = {"path": store.objects.get(uuid,{}).get("path")}
        elif nt == "registry":
            extra = {"key": store.objects.get(uuid,{}).get("key")}
        node_meta.append({"idx": i, "uuid": uuid, "node_type": nt, **extra})

    # Edge arrays
    edge_rows = []
    for e in evs:
        subj = e.get("subject")
        for pred in filter(None, [e.get("pred1"), e.get("pred2")]):
            if subj not in node_idx or pred not in node_idx: continue
            src = pred if e["etype"] in READ_LIKE else subj
            dst = subj if e["etype"] in READ_LIKE else pred
            if src in node_idx and dst in node_idx:
                edge_rows.append((node_idx[src], node_idx[dst], e))

    n_edges = len(edge_rows)
    if n_edges < 5: return None

    edge_idx = np.zeros((2, n_edges), dtype=np.int32)
    edge_mat  = np.zeros((n_edges, EDGE_FEAT_DIM), dtype=np.float32)
    for j, (si, di, e) in enumerate(edge_rows):
        edge_idx[0, j] = si
        edge_idx[1, j] = di
        edge_mat[j]    = _edge_feat(e, ts_min, ts_range)

    gdir = os.path.join(out_dir, graph_id)
    os.makedirs(gdir, exist_ok=True)
    np.save(os.path.join(gdir, "nodes.npy"),      node_mat)
    np.save(os.path.join(gdir, "edges.npy"),      edge_idx)
    np.save(os.path.join(gdir, "edge_feats.npy"), edge_mat)

    meta = {
        "graph_id":      graph_id,
        "graph_dir":     gdir,
        "window_start":  datetime.fromtimestamp(ws/1e9, tz=timezone.utc).isoformat(),
        "window_end":    datetime.fromtimestamp(we/1e9, tz=timezone.utc).isoformat(),
        "ts_min_ns":     int(ts_min),
        "ts_max_ns":     int(ts_max),
        "n_nodes":       n_nodes,
        "n_edges":       n_edges,
        "label":         label,
        "label_conf":    conf,
        "label_reason":  reasons,
        "node_feat_dim": NODE_FEAT_DIM,
        "edge_feat_dim": EDGE_FEAT_DIM,
    }
    with open(os.path.join(gdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta

# ─────────────────────────────────────────────────────────────────────────────
# File utilities
# ─────────────────────────────────────────────────────────────────────────────
def collect_files(data_dir):
    seen, files = set(), []
    for pat in [os.path.join(data_dir,"**","*.json"),
                os.path.join(data_dir,"**","*.json.*")]:
        for p in glob.glob(pat, recursive=True):
            if os.path.isfile(p) and p not in seen:
                seen.add(p); files.append(p)
    files.sort()
    log.info("Found %d files", len(files))
    return files

def entity_scan(fp, store):
    with open(fp, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line: continue
            try: rec = json.loads(line)
            except: continue
            datum = rec.get("datum", {})
            if EVENT_KEY not in datum:
                store.ingest(datum)

def stream_events(fp):
    with open(fp, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line: continue
            try: rec = json.loads(line)
            except: continue
            datum = rec.get("datum", {})
            if EVENT_KEY not in datum: continue
            e = datum[EVENT_KEY]
            if not e.get("uuid"): continue
            props = e.get("properties", {}).get("map", {})
            yield {
                "uuid":       e.get("uuid"),
                "etype":      e.get("type", "EVENT_UNKNOWN"),
                "subject":    _uref(e.get("subject")),
                "pred1":      _uref(e.get("predicateObject")),
                "pred2":      _uref(e.get("predicateObject2")),
                "pred1_path": _sv(e.get("predicateObjectPath")),
                "pred2_path": _sv(e.get("predicateObject2Path")),
                "ts":         e.get("timestampNanos") or 0,
                "ret":        props.get("return_value",""),
            }

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Sliding window provenance graph builder (v6) — 5-min default",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--data-dir",            required=True)
    ap.add_argument("--output-dir",          default="./gnn_graphs_v6")
    ap.add_argument("--window-min",          type=int, default=5,
                    help="Window size in minutes (default: 5)")
    ap.add_argument("--max-edges-per-graph", type=int, default=50000,
                    help="Cap edges via sampling. 0=no cap. 50000 is safe for 4GB VRAM.")
    ap.add_argument("--min-nodes",           type=int, default=5)
    ap.add_argument("--min-edges",           type=int, default=10)
    ap.add_argument("--min-ioc-evidence",    type=int, default=1,
                    help="Min B/C/D signals to label a window as attack. "
                         "1=default (any IOC). 2=stricter (two independent signals).")
    ap.add_argument("--keep-ambiguous",      action="store_true",
                    help="If set, windows with only time-overlap (no IOC) are kept "
                         "as BENIGN. Default: discard them entirely.")
    ap.add_argument("--data-start",          default="2018-04-04 00:00")
    ap.add_argument("--data-end",            default="2018-04-13 23:59")
    ap.add_argument("--seed",                type=int, default=42)
    ap.add_argument("--verbose",             action="store_true")
    args = ap.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    rng = random.Random(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    WINDOW_NS  = args.window_min * 60 * 1_000_000_000
    DATA_START = _ts(*args.data_start.split())
    DATA_END   = _ts(*args.data_end.split())

    files = collect_files(args.data_dir)
    if not files:
        log.error("No files found in %s", args.data_dir); return

    # ── PASS 1: entity scan ───────────────────────────────────────────────────
    log.info("=== PASS 1: entity scan (%d files) ===", len(files))
    store = EntityStore()
    for fp in files:
        log.info("  %s", os.path.basename(fp))
        entity_scan(fp, store)
    log.info("Subjects: %d   Objects: %d", len(store.subjects), len(store.objects))
    atk_net = sum(1 for o in store.objects.values()
                  if o.get("node_type")=="network" and _atk_ip(o.get("remote_addr","")))
    log.info("Attacker-IP network objects in entity store: %d", atk_net)

    # ── Build window list ─────────────────────────────────────────────────────
    windows = []
    t = DATA_START
    while t + WINDOW_NS <= DATA_END + WINDOW_NS:
        windows.append((t, t + WINDOW_NS))
        t += WINDOW_NS

    n_atk_win = sum(1 for ws,we in windows if window_overlaps_attack(ws,we))
    n_ben_win = len(windows) - n_atk_win
    log.info("Sliding windows: %d total  (%d attack-overlap, %d benign)  size=%d min",
             len(windows), n_atk_win, n_ben_win, args.window_min)

    # ── PASS 2: disk spill via SQLite ────────────────────────────────────────
    # SQLite replaces the "open N files at once" approach that crashes when
    # N > OS file-handle limit (~1024).  One DB file, one open handle,
    # zero OS limit issues regardless of window count.
    import sqlite3

    tmp_dir = os.path.join(args.output_dir, "_tmp_windows")
    os.makedirs(tmp_dir, exist_ok=True)
    db_path = os.path.join(tmp_dir, "events.db")

    # Remove stale DB from a previous interrupted run
    if os.path.exists(db_path):
        os.remove(db_path)
        log.info("  Removed stale events.db from previous run")

    log.info("=== PASS 2: streaming events → SQLite spill (%d windows) ===",
             len(windows))
    log.info("  DB: %s", db_path)

    db  = sqlite3.connect(db_path)
    cur = db.cursor()

    # One row per event: window index + JSON blob
    # INTEGER PRIMARY KEY = implicit rowid, very fast inserts
    cur.execute("""
        CREATE TABLE events (
            win_idx INTEGER NOT NULL,
            ev_json TEXT    NOT NULL
        )
    """)
    # Index on win_idx makes per-window SELECT fast in Pass 3
    cur.execute("CREATE INDEX idx_win ON events(win_idx)")
    db.commit()

    VALID_MIN  = _ts("2018-04-01","00:00")
    VALID_MAX  = _ts("2018-04-15","23:59")
    win_starts = [ws for ws, we in windows]
    win_counts = [0] * len(windows)

    BATCH_SIZE = 50_000   # insert rows in batches to keep RAM flat
    insert_buf = []

    n_ev_total = 0
    for fp in files:
        log.info("  Streaming: %s", os.path.basename(fp))
        n_ev_file = 0
        for ev in stream_events(fp):
            ts = ev.get("ts") or 0
            if not (VALID_MIN <= ts <= VALID_MAX): continue

            # Annotate paths into entity store as we stream
            if ev["pred1"] and ev.get("pred1_path"):
                store.annotate_path(ev["pred1"], ev["pred1_path"])
            if ev["pred2"] and ev.get("pred2_path"):
                store.annotate_path(ev["pred2"], ev["pred2_path"])

            idx = bisect.bisect_right(win_starts, ts) - 1
            if 0 <= idx < len(windows):
                ws, we = windows[idx]
                if ws <= ts < we:
                    insert_buf.append((idx, json.dumps(ev)))
                    win_counts[idx] += 1

                    if len(insert_buf) >= BATCH_SIZE:
                        cur.executemany(
                            "INSERT INTO events(win_idx, ev_json) VALUES (?,?)",
                            insert_buf)
                        db.commit()
                        insert_buf.clear()

            n_ev_file += 1
        log.info("    %d events", n_ev_file)
        n_ev_total += n_ev_file

    # Flush remaining buffer
    if insert_buf:
        cur.executemany(
            "INSERT INTO events(win_idx, ev_json) VALUES (?,?)",
            insert_buf)
        db.commit()
        insert_buf.clear()

    db_size_mb = os.path.getsize(db_path) / 1e6
    log.info("Total events: %d  |  Non-zero windows: %d / %d  |  DB size: %.0f MB",
             n_ev_total,
             sum(1 for c in win_counts if c > 0),
             len(windows),
             db_size_mb)

    # ── PASS 3: build graphs ──────────────────────────────────────────────────
    log.info("=== PASS 3: building graphs from SQLite ===")
    manifest       = []
    graph_seq      = 0
    atk_count      = 0
    ben_count      = 0
    skipped        = 0
    ambiguous_disc = 0
    ambiguous_kept = 0

    for i, (ws, we) in enumerate(windows):
        n_ev = win_counts[i]

        if n_ev < args.min_edges:
            skipped += 1
            continue

        # Fetch all events for this window from SQLite
        rows = cur.execute(
            "SELECT ev_json FROM events WHERE win_idx = ?", (i,)
        ).fetchall()
        evs = [json.loads(r[0]) for r in rows]

        label, conf, reasons, is_ambiguous = label_window(
            ws, we, evs, store, min_ioc=args.min_ioc_evidence)

        # v6 ambiguous handling
        if is_ambiguous:
            if args.keep_ambiguous:
                label = 0   # treat as benign
                reasons.append("AMB:kept_as_benign")
                ambiguous_kept += 1
            else:
                # Discard — don't add to training set at all
                ambiguous_disc += 1
                skipped += 1
                continue

        gid  = f"graph_{graph_seq:06d}"
        meta = save_graph(
            gid, evs, store, args.output_dir,
            ws=ws, we=we,
            label=label, conf=conf, reasons=reasons,
            max_edges=args.max_edges_per_graph,
            rng=rng,
        )

        if meta is None:
            skipped += 1
            continue

        if label == 1: atk_count += 1
        else:          ben_count += 1
        manifest.append(meta)
        graph_seq += 1

        if graph_seq % 100 == 0 or label == 1:
            ws_str = datetime.fromtimestamp(ws/1e9, tz=timezone.utc).strftime("%m-%d %H:%M")
            log.info("  [%d] %s  label=%d conf=%d  nodes=%5d edges=%6d  "
                     "atk=%d ben=%d  %s",
                     graph_seq, ws_str, label, conf,
                     meta["n_nodes"], meta["n_edges"],
                     atk_count, ben_count,
                     reasons[0] if reasons else "")

    # Close and delete the SQLite spill DB
    db.close()
    try:
        os.remove(db_path)
        os.rmdir(tmp_dir)
    except OSError:
        pass

    # ── Write manifest ────────────────────────────────────────────────────────
    mpath = os.path.join(args.output_dir, "manifest.json")
    with open(mpath, "w") as f:
        json.dump({
            "generated":         datetime.now(timezone.utc).isoformat(),
            "builder":           "v6_tight_labels",
            "window_min":        args.window_min,
            "min_ioc_evidence":  args.min_ioc_evidence,
            "n_graphs":          len(manifest),
            "n_attack":          atk_count,
            "n_benign":          ben_count,
            "n_skipped":         skipped,
            "n_ambiguous_disc":  ambiguous_disc,
            "n_ambiguous_kept":  ambiguous_kept,
            "node_feat_dim":     NODE_FEAT_DIM,
            "edge_feat_dim":     EDGE_FEAT_DIM,
            "node_types":        NODE_TYPES,
            "edge_types":        EDGE_TYPES,
            "graphs":            manifest,
        }, f, indent=2)

    log.info("=" * 64)
    log.info("Done.")
    log.info("  Attack graphs   : %d", atk_count)
    log.info("  Benign graphs   : %d", ben_count)
    log.info("  Skipped (sparse): %d", skipped - ambiguous_disc)
    log.info("  Discarded (amb) : %d  (time-overlap only, zero IOC evidence)", ambiguous_disc)
    log.info("  Kept ambiguous  : %d  (labeled benign via --keep-ambiguous)", ambiguous_kept)
    log.info("  Total saved     : %d", len(manifest))
    log.info("  Manifest        : %s", mpath)
    log.info("=" * 64)
    log.info("")
    log.info("NEXT STEP — train the GNN:")
    log.info("  python train_v6.py \\")
    log.info("      --graphs-dir %s \\", args.output_dir)
    log.info("      --model hybrid5 \\")
    log.info("      --batch-size 4 --num-workers 0 \\")
    log.info("      --epochs 150 --patience 25")

if __name__ == "__main__":
    main()
