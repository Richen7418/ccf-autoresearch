#!/usr/bin/env python3
"""Zero-dependency interactive Web UI & closed-loop HITL workbench for ccf-autoresearch.

Runs either:
  1. Directly on the Linux NAS/GPU control host (e.g. via tmux) with instant POSIX NAS reads, OR
  2. Directly on macOS using NASBridge over SSH (single batched SSH roundtrip, no tunnel needed).

Python 3.7+ compatible, standard library only (no Node/npm/pip packages, no external CDNs).
"""

import argparse
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import posixpath
import re
import shlex
import sys
import threading
import time
import urllib.parse
import webbrowser
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(SCRIPT_DIR)
UI_DIR = os.path.join(SKILL_DIR, "ui")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from nas_bridge import NASBridge  # noqa: E402
from research_state import (  # noqa: E402
    DEFAULT_RESERVE_CAPACITY,
    VALID_HITL_ACTIONS,
    add_human_directive,
    ar_paths,
    compute_slice_champions,
    find_stage_a_baseline,
    find_stage_b_baseline,
    get_active_frontier_nodes,
    load_human_directives,
    metric_delta,
    normalize_runtime,
    slice_direction,
    update_human_directive_status,
    verify_eval_locks,
)
from translate_zh import (  # noqa: E402
    DEFAULT_EFFORT as DEFAULT_ZH_EFFORT,
    DEFAULT_MODEL as DEFAULT_ZH_MODEL,
    build_zh_by_text,
    load_zh_cache,
    translate_project,
)

DEFAULT_PROJECTS_ROOT = os.environ.get("CCF_AR_PROJECTS_ROOT", "/mnt/nas/projects")
DEFAULT_CONTROL_SERVER = os.environ.get("CCF_AR_CONTROL_SERVER", "").strip() or None
STATIC_ASSETS = {
    "index.html": ("text/html; charset=utf-8", "index.html"),
    "styles.css": ("text/css; charset=utf-8", "styles.css"),
    "app.js": ("application/javascript; charset=utf-8", "app.js"),
}
SAFE_MD_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]+\.md$")
SAFE_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{6,40}$")


def _extract_primary(metrics: Any, primary_key: str) -> Optional[float]:
    if not isinstance(metrics, dict):
        return None
    val = metrics.get(primary_key)
    if val is None and "primary_metric" in metrics:
        val = metrics.get("primary_metric")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _compute_champion_node_id(
    nodes: Dict[str, Any], primary_key: str, direction: str
) -> Optional[str]:
    best_nid = None
    best_val = None
    best_stage_rank = -1
    for nid, n in nodes.items():
        if n.get("is_baseline") or n.get("status") in ("crash", "pruned"):
            continue
        val = _extract_primary(n.get("metrics"), primary_key)
        if val is None:
            continue
        stage_rank = 1 if n.get("stage") == "B" else 0
        if best_val is None:
            best_nid = nid
            best_val = val
            best_stage_rank = stage_rank
            continue
        # Compare stage-adjusted if same stage, or raw best metric overall
        better = (val > best_val) if direction == "maximize" else (val < best_val)
        if better or (val == best_val and stage_rank > best_stage_rank):
            best_nid = nid
            best_val = val
            best_stage_rank = stage_rank
    return best_nid


class ResearchWebService:
    """Thread-safe NAS data aggregator & HITL controller backing the HTTP handlers."""

    def __init__(
        self,
        project_dir: Optional[str] = None,
        projects_root: Optional[str] = None,
        server: Optional[str] = None,
        config_path: Optional[str] = None,
        force_local: bool = False,
    ) -> None:
        self.project_dir = posixpath.normpath(project_dir.rstrip("/")) if project_dir else None
        if projects_root:
            self.projects_root = posixpath.normpath(projects_root.rstrip("/"))
        elif not self.project_dir:
            self.projects_root = DEFAULT_PROJECTS_ROOT
        else:
            self.projects_root = None

        self.server = server
        self.config_path = config_path
        self.force_local = force_local
        self._projects_cache_ts = 0.0
        self._projects_cache = []  # type: List[Dict[str, Any]]
        self._lock = threading.Lock()
        self._bridge_cache = {}  # type: Dict[str, NASBridge]
        self._translate_locks = {}  # type: Dict[str, threading.Lock]

    def _get_bridge(self, target_dir: str) -> NASBridge:
        norm = posixpath.normpath(target_dir.rstrip("/") or "/")
        with self._lock:
            br = self._bridge_cache.get(norm)
            if br is None:
                br = NASBridge(
                    norm,
                    server=self.server,
                    config_path=self.config_path,
                    force_local=self.force_local,
                )
                self._bridge_cache[norm] = br
            return br

    def mode_info(self) -> Dict[str, Any]:
        probe_dir = self.project_dir or self.projects_root or "/"
        br = self._get_bridge(probe_dir)
        return {
            "storage": "ssh-nas" if br.is_remote else "direct-nas",
            "server": self.server or ("local" if not br.is_remote else "auto"),
            "projects_root": self.projects_root or "",
            "default_project": self.project_dir or "",
        }

    def is_allowed_project(self, candidate: str) -> Optional[str]:
        if not candidate or "\x00" in candidate:
            return None
        raw_parts = [p for p in candidate.strip().replace("\\", "/").split("/") if p]
        if ".." in raw_parts:
            return None
        norm = posixpath.normpath(candidate.strip().rstrip("/"))
        if not norm.startswith("/"):
            return None
        if self.project_dir and norm == self.project_dir:
            return norm
        if self.projects_root:
            root = self.projects_root.rstrip("/")
            if posixpath.dirname(norm) == root and posixpath.basename(norm) not in ("", ".", ".."):
                return norm
        return None

    def list_projects(self, refresh: bool = False) -> List[Dict[str, Any]]:
        now = time.time()
        if not refresh and self._projects_cache and (now - self._projects_cache_ts) < 10.0:
            return list(self._projects_cache)

        candidates = []  # type: List[str]
        if self.project_dir:
            candidates.append(self.project_dir)

        probe_target = self.projects_root or self.project_dir or "/"
        probe_br = self._get_bridge(probe_target)

        # Single-roundtrip scan on both direct NAS and SSH-NAS
        scan_script = r"""
import json, os, sys
p_dir = sys.argv[1]
p_root = sys.argv[2]
targets = []
seen = set()
if p_dir and os.path.isfile(os.path.join(p_dir, ".autoresearch", "spec.json")):
    targets.append(p_dir)
    seen.add(os.path.normpath(p_dir))
if p_root and os.path.isdir(p_root):
    try:
        entries = sorted(os.listdir(p_root), reverse=True)
    except OSError:
        entries = []
    for name in entries:
        full = os.path.normpath(os.path.join(p_root, name))
        if full in seen or not os.path.isdir(full):
            continue
        if os.path.isfile(os.path.join(full, ".autoresearch", "spec.json")):
            targets.append(full)
            seen.add(full)
out = []
for proj in targets:
    ar = os.path.join(proj, ".autoresearch")
    try:
        spec = json.load(open(os.path.join(ar, "spec.json"), "r", encoding="utf-8"))
    except Exception:
        continue
    tree = {}
    try:
        tree = json.load(open(os.path.join(ar, "tree.json"), "r", encoding="utf-8"))
    except Exception:
        pass
    rt = {}
    try:
        rt = json.load(open(os.path.join(ar, "runtime", "state.json"), "r", encoding="utf-8"))
    except Exception:
        pass
    hd = {}
    try:
        hd = json.load(open(os.path.join(ar, "human_directives.json"), "r", encoding="utf-8"))
    except Exception:
        pass
    nodes = tree.get("nodes") or {}
    parked_n = sum(1 for n in nodes.values() if isinstance(n, dict) and n.get("status") == "parked")
    active_hd = sum(1 for d in (hd.get("directives") or []) if isinstance(d, dict) and str(d.get("status") or "active") == "active" and d.get("consumed_wave") is None)
    out.append({
        "project_dir": proj,
        "name": os.path.basename(proj),
        "title": spec.get("title") or os.path.basename(proj),
        "venue": spec.get("venue") or "",
        "domain": spec.get("domain") or "",
        "primary_metric": spec.get("primary_metric") or "primary_metric",
        "direction": spec.get("direction") or "maximize",
        "wave": int(rt.get("wave") or 0),
        "phase": str(rt.get("phase") or "IDLE"),
        "active_runs": len(rt.get("active_run_ids") or []),
        "node_count": len(nodes),
        "parked_count": parked_n,
        "pending_hitl_count": active_hd,
        "updated_at": str(tree.get("updated_at") or rt.get("updated_at") or ""),
    })
print(json.dumps(out, ensure_ascii=False))
"""
        cmd = "python3 -B - {} {}".format(
            shlex.quote(self.project_dir or ""),
            shlex.quote(self.projects_root or ""),
        )
        res = probe_br.run_shell(cmd, input_text=scan_script, timeout=25)
        if res.returncode != 0:
            raise RuntimeError("Project scan failed: {}".format(res.stderr.strip() or res.stdout.strip()))
        lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
        parsed = json.loads(lines[-1]) if lines else []
        with self._lock:
            self._projects_cache = parsed
            self._projects_cache_ts = time.time()
        return list(parsed)

    def _read_project_bundle(self, project_dir: str) -> Dict[str, Any]:
        """Load spec, tree, runtime, human_directives, eval_locks, daemon_log_tail in 1 fast call."""
        br = self._get_bridge(project_dir)
        paths = ar_paths(br)
        if not br.is_remote:
            if not br.isfile(paths["spec"]):
                raise FileNotFoundError("Project not initialized (.autoresearch/spec.json missing)")
            spec = br.read_json(paths["spec"])
            tree = br.read_json(paths["tree"], default={"nodes": {}, "reviews": []})
            runtime = normalize_runtime(br.read_json(paths["runtime"], default={}))
            directives_data = load_human_directives(br, paths)
            zh_cache = load_zh_cache(br, paths)
            eval_ok, eval_issues = verify_eval_locks(br, spec)
            log_path = posixpath.join(project_dir, "daemon.log")
            daemon_tail = []  # type: List[str]
            if os.path.isfile(log_path):
                try:
                    with open(log_path, "rb") as fh:
                        fh.seek(0, os.SEEK_END)
                        size = fh.tell()
                        fh.seek(max(0, size - 24576))
                        daemon_tail = fh.read().decode("utf-8", "replace").splitlines()[-50:]
                except OSError:
                    daemon_tail = []
            return {
                "spec": spec,
                "tree": tree,
                "runtime": runtime,
                "human_directives": directives_data,
                "zh_cache": zh_cache,
                "eval_ok": eval_ok,
                "eval_issues": eval_issues,
                "daemon_tail": daemon_tail,
            }

        # Single-SSH batched bundle read on remote NAS host
        fetch_script = r"""
import hashlib, json, os, posixpath, sys
proj = sys.argv[1]
ar = os.path.join(proj, ".autoresearch")
spec_p = os.path.join(ar, "spec.json")
if not os.path.isfile(spec_p):
    sys.stderr.write("spec.json missing")
    sys.exit(2)
spec = json.load(open(spec_p, "r", encoding="utf-8"))
def rjson(p, d):
    try:
        return json.load(open(p, "r", encoding="utf-8"))
    except Exception:
        return d
tree = rjson(os.path.join(ar, "tree.json"), {"nodes": {}, "reviews": []})
runtime = rjson(os.path.join(ar, "runtime", "state.json"), {})
hd = rjson(os.path.join(ar, "human_directives.json"), {"version": 1, "directives": []})
zh_cache = rjson(os.path.join(ar, "zh_cache.json"), {"version": 1, "entries": {}})
locks = spec.get("eval_locks") or {}
repo_dir = spec.get("repo_dir") or os.path.join(proj, "repo")
issues = []
if not locks:
    eval_ok = True
    issues = ["No eval_locks configured in spec.json (warning: consider locking eval files)."]
else:
    for rel, exp in sorted(locks.items()):
        fp = rel if rel.startswith("/") else os.path.join(repo_dir, rel)
        if not os.path.isfile(fp):
            issues.append("MISSING locked eval file: {}".format(fp))
            continue
        h = hashlib.sha256()
        with open(fp, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        act = h.hexdigest()
        if act != exp:
            issues.append("MODIFIED locked eval file {}: expected {}..., got {}...".format(rel, exp[:12], act[:12]))
    eval_ok = len(issues) == 0
daemon_tail = []
lp = os.path.join(proj, "daemon.log")
if os.path.isfile(lp):
    try:
        with open(lp, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            sz = fh.tell()
            fh.seek(max(0, sz - 24576))
            daemon_tail = fh.read().decode("utf-8", "replace").splitlines()[-50:]
    except Exception:
        pass
print(json.dumps({
    "spec": spec,
    "tree": tree,
    "runtime": runtime,
    "human_directives": hd,
    "zh_cache": zh_cache,
    "eval_ok": eval_ok,
    "eval_issues": issues,
    "daemon_tail": daemon_tail,
}, ensure_ascii=False))
"""
        res = br.run_shell(
            "python3 -B - {}".format(shlex.quote(project_dir)),
            input_text=fetch_script,
            timeout=30,
        )
        if res.returncode != 0:
            raise FileNotFoundError(res.stderr.strip() or "Failed to load project from NAS")
        lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
        bundle = json.loads(lines[-1])
        bundle["runtime"] = normalize_runtime(bundle.get("runtime") or {})
        return bundle

    def get_project_state(self, project_dir: str) -> Dict[str, Any]:
        bundle = self._read_project_bundle(project_dir)
        spec = bundle["spec"]
        tree = bundle["tree"]
        runtime = bundle["runtime"]
        hd_data = bundle["human_directives"]
        directives = [d for d in (hd_data.get("directives") or []) if isinstance(d, dict)]

        primary_key = str(spec.get("primary_metric") or "primary_metric")
        direction = str(spec.get("direction") or "maximize")
        nodes = tree.get("nodes", {}) or {}
        base_a = find_stage_a_baseline(tree, primary_key)
        base_b = find_stage_b_baseline(tree, primary_key)
        baseline_nodes = {
            "A": None,
            "B": None,
        }  # type: Dict[str, Optional[Dict[str, Any]]]
        for pref_a in ("baseline_stage_a", "baseline"):
            if pref_a in nodes and nodes[pref_a].get("is_baseline"):
                baseline_nodes["A"] = nodes[pref_a]
                break
        if baseline_nodes["A"] is None:
            for n in nodes.values():
                if n.get("is_baseline") and n.get("stage", "A") == "A":
                    baseline_nodes["A"] = n
                    break
        for pref_b in ("baseline_stage_b", "baseline"):
            if pref_b in nodes and nodes[pref_b].get("stage") == "B":
                baseline_nodes["B"] = nodes[pref_b]
                break
        if baseline_nodes["B"] is None:
            for n in nodes.values():
                if n.get("is_baseline") and n.get("stage") == "B":
                    baseline_nodes["B"] = n
                    break

        slice_champions = compute_slice_champions(tree)
        champion_id = _compute_champion_node_id(nodes, primary_key, direction)
        active_frontier = set(get_active_frontier_nodes(tree))
        active_dir_counts = {}  # type: Dict[str, int]
        for d in directives:
            if str(d.get("status") or "active") == "active" and d.get("node_id"):
                nid_k = str(d.get("node_id"))
                active_dir_counts[nid_k] = active_dir_counts.get(nid_k, 0) + 1

        ui_nodes = {}  # type: Dict[str, Any]
        for nid, raw in nodes.items():
            if not isinstance(raw, dict):
                continue
            stage = str(raw.get("stage") or "A")
            ref_base_val = base_a if stage == "A" else (base_b if base_b is not None else base_a)
            ref_base_node = baseline_nodes.get(stage) or baseline_nodes.get("A")
            pval = _extract_primary(raw.get("metrics"), primary_key)
            delta_base = None
            if pval is not None and ref_base_val is not None and not raw.get("is_baseline"):
                delta_base = round(metric_delta(pval, ref_base_val, direction), 6)

            pid = raw.get("parent_id")
            pnode = nodes.get(pid) if pid else None
            parent_pval = _extract_primary(pnode.get("metrics"), primary_key) if pnode else None
            delta_parent = None
            if pval is not None and parent_pval is not None:
                delta_parent = round(metric_delta(pval, parent_pval, direction), 6)

            sm = raw.get("slice_metrics") or {}
            base_sm = (ref_base_node.get("slice_metrics") or {}) if ref_base_node else {}
            parent_sm = (pnode.get("slice_metrics") or {}) if pnode else {}
            slice_comparisons = []
            if isinstance(sm, dict):
                for sk, sv in sorted(sm.items()):
                    if not isinstance(sv, (int, float)) or isinstance(sv, bool):
                        continue
                    s_dir = slice_direction(sk)
                    s_val = float(sv)
                    b_sv = base_sm.get(sk)
                    p_sv = parent_sm.get(sk)
                    d_base_s = (
                        round(metric_delta(s_val, float(b_sv), s_dir), 6)
                        if isinstance(b_sv, (int, float)) and not raw.get("is_baseline")
                        else None
                    )
                    d_parent_s = (
                        round(metric_delta(s_val, float(p_sv), s_dir), 6)
                        if isinstance(p_sv, (int, float))
                        else None
                    )
                    champ_info = slice_champions.get(sk) or {}
                    slice_comparisons.append(
                        {
                            "name": sk,
                            "direction": s_dir,
                            "value": s_val,
                            "baseline_value": float(b_sv) if isinstance(b_sv, (int, float)) else None,
                            "delta_vs_baseline": d_base_s,
                            "parent_value": float(p_sv) if isinstance(p_sv, (int, float)) else None,
                            "delta_vs_parent": d_parent_s,
                            "is_slice_champion": champ_info.get("node_id") == nid,
                        }
                    )

            raw_diag = raw.get("diagnostics") or {}
            diag_summary = {}  # type: Dict[str, Any]
            if isinstance(raw_diag, dict):
                for dk in ("late_slope", "continuous_proxy_late_slope", "val_loss_late_slope",
                           "weight_norm_change_pct", "rank_change_pct", "grokking_signals", "serendipity"):
                    if dk in raw_diag:
                        diag_summary[dk] = raw_diag[dk]

            # Compact node copy (strips massive raw diagnostics blobs from full-tree payload)
            compact = dict(raw)
            compact.pop("diagnostics", None)
            compact["diagnostics_keys"] = sorted(raw_diag.keys()) if isinstance(raw_diag, dict) else []
            compact["has_diagnostics"] = bool(raw_diag)
            compact["diagnostics_summary"] = diag_summary
            compact["primary_value"] = pval
            compact["delta_vs_baseline"] = delta_base
            compact["delta_vs_parent"] = delta_parent
            compact["parent_primary_value"] = parent_pval
            compact["slice_comparisons"] = slice_comparisons
            compact["is_champion"] = (nid == champion_id)
            compact["is_active_frontier"] = (nid in active_frontier)
            compact["active_directive_count"] = active_dir_counts.get(nid, 0)
            ui_nodes[nid] = compact

        def _reserve_item(n: Dict[str, Any]) -> Dict[str, Any]:
            top_slices = sorted(
                n.get("slice_comparisons") or [],
                key=lambda x: abs(float(x.get("delta_vs_baseline") or 0.0)),
                reverse=True,
            )[:3]
            return {
                "node_id": n.get("node_id"),
                "parent_id": n.get("parent_id"),
                "title": n.get("title") or n.get("node_id"),
                "tier": n.get("tier", 1),
                "stage": n.get("stage", "A"),
                "status": n.get("status", ""),
                "park_priority": float(n.get("park_priority", 3.0) or 3.0),
                "park_reason": n.get("park_reason") or "other",
                "reopen_trigger": n.get("reopen_trigger") or "",
                "reopen_rationale": n.get("reopen_rationale") or "",
                "revisit_count": int(n.get("revisit_count", 0) or 0),
                "human_override": bool(n.get("human_override")),
                "human_priority": bool(n.get("human_priority")),
                "human_note": n.get("human_note") or "",
                "primary_value": n.get("primary_value"),
                "delta_vs_baseline": n.get("delta_vs_baseline"),
                "slice_highlights": top_slices,
                "slice_evidence": n.get("slice_evidence") or "",
                "scaling_evidence": n.get("scaling_evidence") or "",
                "hypothesis": n.get("hypothesis") or "",
                "updated_at": n.get("updated_at") or "",
            }

        parked_items = [_reserve_item(n) for n in ui_nodes.values() if n.get("status") == "parked"]
        parked_items.sort(key=lambda x: (x["park_priority"], x["updated_at"]), reverse=True)

        revisiting_items = [
            _reserve_item(n)
            for n in ui_nodes.values()
            if n.get("status") in ("revisiting", "revisited_expanded") or n.get("human_override")
        ]
        revisiting_items.sort(key=lambda x: x["updated_at"], reverse=True)

        evicted_items = [
            _reserve_item(n) for n in ui_nodes.values() if n.get("status") == "evicted_from_reserve"
        ]
        evicted_items.sort(key=lambda x: (x["park_priority"], x["updated_at"]), reverse=True)

        reviews = list(tree.get("reviews") or [])
        reviews_desc = list(reversed(reviews))
        zh_entries = (bundle.get("zh_cache") or {}).get("entries") or {}
        zh_by_text, untranslated_count = build_zh_by_text(spec, tree, zh_entries)

        return {
            "project_dir": project_dir,
            "spec": spec,
            "runtime": runtime,
            "eval_locks": {"ok": bundle["eval_ok"], "issues": bundle["eval_issues"]},
            "primary_metric": primary_key,
            "direction": direction,
            "baselines": {"stage_a": base_a, "stage_b": base_b},
            "champion_node_id": champion_id,
            "active_frontier": sorted(active_frontier),
            "slice_champions": slice_champions,
            "nodes": ui_nodes,
            "reserve_pool": {
                "capacity": DEFAULT_RESERVE_CAPACITY,
                "parked": parked_items,
                "revisiting": revisiting_items,
                "evicted": evicted_items,
            },
            "reviews": reviews_desc,
            "human_directives": list(reversed(directives)),
            "zh_by_text": zh_by_text,
            "untranslated_count": untranslated_count,
            "daemon_log_tail": bundle.get("daemon_tail") or [],
            "updated_at": tree.get("updated_at") or "",
        }

    def get_node_detail(self, project_dir: str, node_id: str) -> Dict[str, Any]:
        br = self._get_bridge(project_dir)
        paths = ar_paths(br)
        tree = br.read_json(paths["tree"], default={"nodes": {}, "reviews": []})
        spec = br.read_json(paths["spec"], default={})
        nodes = tree.get("nodes", {}) or {}
        if node_id not in nodes:
            raise KeyError("node_id '{}' not found.".format(node_id))

        node = nodes[node_id]
        raw_diag = node.get("diagnostics") or {}
        diag_str = json.dumps(raw_diag, indent=2, ensure_ascii=False) if raw_diag else "{}"
        diag_truncated = len(diag_str) > 40000
        if diag_truncated:
            diag_str = diag_str[:40000] + "\n... [truncated]"

        # Read matching review markdowns & optional literature card & git stat in 1 call on remote
        matched_reviews = [
            r for r in (tree.get("reviews") or [])
            if isinstance(r, dict) and r.get("node_id") == node_id
        ]
        review_files = [str(r.get("file") or "") for r in matched_reviews if r.get("file")]
        card_hint = str(node.get("inspiration_card") or "").strip()
        commit_hash = str(node.get("commit") or "").strip()
        repo_dir = str(spec.get("repo_dir") or posixpath.join(project_dir, "repo"))

        fetch_extras = r"""
import json, os, re, subprocess, sys
proj, ar_reviews, ar_lit, repo_dir, commit_hash, card_hint = sys.argv[1:7]
rev_files = json.loads(sys.argv[7])
rev_docs = {}
for rf in rev_files:
    bn = os.path.basename(rf)
    fp = os.path.join(ar_reviews, bn)
    if os.path.isfile(fp):
        try:
            rev_docs[rf] = open(fp, "r", encoding="utf-8", errors="replace").read(24000)
        except OSError:
            pass
lit_doc = None
if card_hint and os.path.isdir(ar_lit):
    cand = os.path.basename(card_hint)
    paths_try = [os.path.join(ar_lit, cand), os.path.join(ar_lit, cand + ".md")]
    if not any(os.path.isfile(p) for p in paths_try):
        try:
            for fn in sorted(os.listdir(ar_lit)):
                if fn.endswith(".md") and (cand.lower() in fn.lower()):
                    paths_try.append(os.path.join(ar_lit, fn))
        except OSError:
            pass
    for p in paths_try:
        if os.path.isfile(p):
            try:
                lit_doc = {"name": os.path.basename(p), "content": open(p, "r", encoding="utf-8", errors="replace").read(24000)}
                break
            except OSError:
                pass
git_stat = ""
if commit_hash and re.fullmatch(r"[0-9a-fA-F]{6,40}", commit_hash) and os.path.isdir(repo_dir):
    try:
        p = subprocess.run(
            ["git", "-C", repo_dir, "show", "--stat", "--oneline", commit_hash],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=8
        )
        if p.returncode == 0:
            git_stat = p.stdout[:8000]
    except Exception:
        pass
print(json.dumps({"review_docs": rev_docs, "lit_doc": lit_doc, "git_stat": git_stat}, ensure_ascii=False))
"""
        res = br.run_shell(
            "python3 -B - {} {} {} {} {} {} {}".format(
                shlex.quote(project_dir),
                shlex.quote(paths["reviews"]),
                shlex.quote(paths["literature"]),
                shlex.quote(repo_dir),
                shlex.quote(commit_hash),
                shlex.quote(card_hint),
                shlex.quote(json.dumps(review_files)),
            ),
            input_text=fetch_extras,
            timeout=20,
        )
        extras = {"review_docs": {}, "lit_doc": None, "git_stat": ""}
        if res.returncode == 0 and res.stdout.strip():
            lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
            if lines:
                extras = json.loads(lines[-1])

        reviews_full = []
        for rev in reversed(matched_reviews):
            rf = str(rev.get("file") or "")
            item = dict(rev)
            item["content"] = extras.get("review_docs", {}).get(rf, "")
            reviews_full.append(item)

        clean_node = dict(node)
        clean_node.pop("diagnostics", None)
        return {
            "node": clean_node,
            "diagnostics_preview": diag_str,
            "diagnostics_truncated": diag_truncated,
            "reviews_full": reviews_full,
            "inspiration_card_doc": extras.get("lit_doc"),
            "git_stat": extras.get("git_stat") or "",
        }

    def get_doc(self, project_dir: str, kind: str, name: str = "") -> Dict[str, Any]:
        br = self._get_bridge(project_dir)
        paths = ar_paths(br)
        k = (kind or "").strip().lower()
        if k == "mission":
            return {"kind": "mission", "name": "mission.md", "content": br.read_text(paths["mission"], default="(no mission.md)")}
        if k == "journal":
            txt = br.read_text(paths["journal"], default="")
            if len(txt) > 80000:
                txt = "... [truncated earlier journal]\n\n" + txt[-80000:]
            return {"kind": "journal", "name": "journal.md", "content": txt or "(no journal entries yet)"}
        if k == "daemon_log":
            lp = posixpath.join(project_dir, "daemon.log")
            res = br.run_shell("tail -n 160 {}".format(shlex.quote(lp)), timeout=15)
            txt = res.stdout if res.returncode == 0 else "(daemon.log not found)"
            return {"kind": "daemon_log", "name": "daemon.log", "content": txt}
        if k == "literature":
            if name:
                if not SAFE_MD_NAME_RE.fullmatch(name):
                    raise ValueError("Invalid literature filename.")
                fp = posixpath.join(paths["literature"], name)
                return {"kind": "literature", "name": name, "content": br.read_text(fp, default="(file not found)")}
            list_script = r"""
import json, os, sys
lit_dir = sys.argv[1]
items = []
if os.path.isdir(lit_dir):
    for fn in sorted(os.listdir(lit_dir), reverse=True):
        if fn.endswith(".md"):
            fp = os.path.join(lit_dir, fn)
            try:
                head = open(fp, "r", encoding="utf-8", errors="replace").read(600)
            except OSError:
                head = ""
            items.append({"name": fn, "preview": head})
print(json.dumps(items, ensure_ascii=False))
"""
            res = br.run_shell(
                "python3 -B - {}".format(shlex.quote(paths["literature"])),
                input_text=list_script,
                timeout=15,
            )
            files = []
            if res.returncode == 0 and res.stdout.strip():
                files = json.loads([ln for ln in res.stdout.splitlines() if ln.strip()][-1])
            return {"kind": "literature", "files": files}
        raise ValueError("Unsupported doc kind '{}'".format(kind))

    def post_directive(
        self,
        project_dir: str,
        action: str,
        text: str,
        node_id: str = "",
        priority: str = "high",
        sticky: bool = False,
    ) -> Dict[str, Any]:
        br = self._get_bridge(project_dir)
        paths = ar_paths(br)
        spec = br.read_json(paths["spec"])
        tree = br.read_json(paths["tree"], default={"nodes": {}, "reviews": []})
        rec = add_human_directive(
            bridge=br,
            paths=paths,
            spec=spec,
            tree=tree,
            action=action,
            text=text,
            node_id=node_id,
            priority=priority,
            sticky=sticky,
        )
        self._projects_cache_ts = 0.0
        return rec

    def post_directive_status(
        self, project_dir: str, directive_id: str, new_status: str
    ) -> Dict[str, Any]:
        br = self._get_bridge(project_dir)
        paths = ar_paths(br)
        rec = update_human_directive_status(br, paths, directive_id, new_status)
        self._projects_cache_ts = 0.0
        return rec

    def translate_project_zh(
        self,
        project_dir: str,
        model: str = DEFAULT_ZH_MODEL,
        effort: str = DEFAULT_ZH_EFFORT,
    ) -> Dict[str, Any]:
        with self._lock:
            proj_lock = self._translate_locks.get(project_dir)
            if proj_lock is None:
                proj_lock = threading.Lock()
                self._translate_locks[project_dir] = proj_lock
        with proj_lock:
            br = self._get_bridge(project_dir)
            paths = ar_paths(br)
            spec = br.read_json(paths["spec"])
            tree = br.read_json(paths["tree"], default={"nodes": {}, "reviews": []})
            return translate_project(
                bridge=br,
                paths=paths,
                spec=spec,
                tree=tree,
                model=model,
                effort=effort,
            )


def make_handler(service: ResearchWebService, auth_token: str = ""):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, status: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _check_auth(self, parsed: urllib.parse.ParseResult) -> bool:
            if not auth_token:
                return True
            hdr = self.headers.get("X-CCF-Token", "")
            if hdr and hmac.compare_digest(hdr, auth_token):
                return True
            qs = urllib.parse.parse_qs(parsed.query)
            q_tok = (qs.get("token") or [""])[0]
            if q_tok and hmac.compare_digest(q_tok, auth_token):
                return True
            return False

        def _require_allowed_project(self, raw_proj: str) -> Optional[str]:
            allowed = service.is_allowed_project(raw_proj)
            if not allowed:
                self._send_json(403, {"ok": False, "error": "Forbidden or unknown project path."})
                return None
            return allowed

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                ctype, fname = STATIC_ASSETS["index.html"]
                fpath = os.path.join(UI_DIR, fname)
                if not os.path.isfile(fpath):
                    self._send_json(404, {"error": "UI assets missing"})
                    return
                with open(fpath, "rb") as fh:
                    self._send_bytes(200, ctype, fh.read())
                return

            if path.startswith("/assets/"):
                asset_name = path[len("/assets/"):]
                if asset_name not in STATIC_ASSETS:
                    self._send_json(404, {"error": "Asset not found"})
                    return
                ctype, fname = STATIC_ASSETS[asset_name]
                fpath = os.path.join(UI_DIR, fname)
                if not os.path.isfile(fpath):
                    self._send_json(404, {"error": "Asset file missing"})
                    return
                with open(fpath, "rb") as fh:
                    self._send_bytes(200, ctype, fh.read())
                return

            if path.startswith("/api/"):
                if not self._check_auth(parsed):
                    self._send_json(401, {"ok": False, "error": "Unauthorized: invalid or missing token.", "auth_required": True})
                    return
                try:
                    if path == "/api/projects":
                        refresh = (qs.get("refresh") or [""])[0] == "1"
                        projects = service.list_projects(refresh=refresh)
                        self._send_json(200, {"ok": True, "projects": projects, "mode": service.mode_info(), "auth_required": bool(auth_token)})
                        return

                    if path == "/api/project":
                        raw_p = (qs.get("project") or [""])[0]
                        proj = self._require_allowed_project(raw_p)
                        if not proj:
                            return
                        state = service.get_project_state(proj)
                        self._send_json(200, {"ok": True, "data": state})
                        return

                    if path == "/api/node":
                        raw_p = (qs.get("project") or [""])[0]
                        nid = (qs.get("node_id") or [""])[0]
                        proj = self._require_allowed_project(raw_p)
                        if not proj:
                            return
                        if not nid:
                            self._send_json(400, {"ok": False, "error": "Missing node_id"})
                            return
                        detail = service.get_node_detail(proj, nid)
                        self._send_json(200, {"ok": True, "data": detail})
                        return

                    if path == "/api/doc":
                        raw_p = (qs.get("project") or [""])[0]
                        kind = (qs.get("kind") or [""])[0]
                        name = (qs.get("name") or [""])[0]
                        proj = self._require_allowed_project(raw_p)
                        if not proj:
                            return
                        doc = service.get_doc(proj, kind, name=name)
                        self._send_json(200, {"ok": True, "data": doc})
                        return

                    self._send_json(404, {"ok": False, "error": "Unknown API route"})
                    return
                except KeyError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": "{}: {}".format(type(exc).__name__, str(exc))})
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if not path.startswith("/api/"):
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            if not self._check_auth(parsed):
                self._send_json(401, {"ok": False, "error": "Unauthorized: invalid or missing token.", "auth_required": True})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                length = 0
            if length <= 0 or length > 1024 * 1024:
                self._send_json(400, {"ok": False, "error": "Invalid request body size"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object.")
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": "Invalid JSON: {}".format(exc)})
                return

            proj = self._require_allowed_project(str(payload.get("project") or ""))
            if not proj:
                return

            try:
                if path == "/api/hitl/directive":
                    action = str(payload.get("action") or "guide").strip().lower()
                    if action not in VALID_HITL_ACTIONS:
                        raise ValueError("Invalid action '{}'".format(action))
                    rec = service.post_directive(
                        project_dir=proj,
                        action=action,
                        text=str(payload.get("text") or ""),
                        node_id=str(payload.get("node_id") or ""),
                        priority=str(payload.get("priority") or "high"),
                        sticky=bool(payload.get("sticky")),
                    )
                    self._send_json(200, {"ok": True, "directive": rec})
                    return

                if path == "/api/hitl/promote-reserve":
                    nid = str(payload.get("node_id") or "").strip()
                    if not nid:
                        raise ValueError("node_id is required.")
                    rec = service.post_directive(
                        project_dir=proj,
                        action="promote_reserve",
                        text=str(payload.get("text") or ""),
                        node_id=nid,
                        priority=str(payload.get("priority") or "high"),
                        sticky=bool(payload.get("sticky")),
                    )
                    self._send_json(200, {"ok": True, "directive": rec})
                    return

                if path == "/api/hitl/directive/status":
                    did = str(payload.get("directive_id") or "").strip()
                    st = str(payload.get("status") or "").strip().lower()
                    if not did or not st:
                        raise ValueError("directive_id and status are required.")
                    rec = service.post_directive_status(proj, did, st)
                    self._send_json(200, {"ok": True, "directive": rec})
                    return

                if path == "/api/translate":
                    model = str(payload.get("model") or DEFAULT_ZH_MODEL)
                    effort = str(payload.get("effort") or DEFAULT_ZH_EFFORT)
                    stats = service.translate_project_zh(proj, model=model, effort=effort)
                    self._send_json(200, stats)
                    return

                self._send_json(404, {"ok": False, "error": "Unknown POST route"})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except KeyError as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": "{}: {}".format(type(exc).__name__, str(exc))})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-dir", default=None, help="Single NAS project directory")
    ap.add_argument(
        "--projects-root",
        default=None,
        help="NAS projects parent directory (default: {} when --project-dir is omitted)".format(
            DEFAULT_PROJECTS_ROOT
        ),
    )
    ap.add_argument(
        "--server",
        default=DEFAULT_CONTROL_SERVER if sys.platform == "darwin" else None,
        help="Control server from cluster.json (optional; defaults to $CCF_AR_CONTROL_SERVER or auto-picks a reachable server on macOS; local NAS on Linux)",
    )
    ap.add_argument("--config", default=None, help="Optional cluster.json path")
    ap.add_argument("--local", action="store_true", help="Force local POSIX NAS reads")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ap.add_argument(
        "--token",
        default=os.environ.get("CCF_AR_UI_TOKEN", ""),
        help="Optional access token for API requests (env: CCF_AR_UI_TOKEN)",
    )
    ap.add_argument("--open", action="store_true", help="Open browser automatically on startup")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    projects_root = args.projects_root
    if not args.project_dir and not projects_root:
        projects_root = DEFAULT_PROJECTS_ROOT

    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        print(
            "WARNING: Binding to '{}' without --token exposes NAS read/HITL controls on that network. "
            "Pass --token <secret> or keep --host 127.0.0.1 with SSH port forwarding.".format(args.host),
            file=sys.stderr,
        )

    service = ResearchWebService(
        project_dir=args.project_dir,
        projects_root=projects_root,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(service, auth_token=args.token))
    actual_port = httpd.server_address[1]
    url_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = "http://{}:{}".format(url_host, actual_port)
    mode = service.mode_info()
    print(
        "ccf-autoresearch Web UI listening on {}:{} (storage={}, server={}, root={})".format(
            args.host,
            actual_port,
            mode["storage"],
            mode["server"],
            projects_root or args.project_dir,
        ),
        flush=True,
    )
    print("Open: {}".format(url), flush=True)
    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Web UI cleanly.", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
