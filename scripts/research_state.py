#!/usr/bin/env python3
"""NAS-persisted research state, solution tree, Stage-A->B hard gate & GitHub doc renderer.

Python 3.7+ compatible, zero external dependencies.
All project state stays 100% on NAS (direct POSIX mount or SSH via cluster.json).
"""

import argparse
import copy
import json
import math
import os
import posixpath
import re
import shlex
import sys
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from nas_bridge import NASBridge  # noqa: E402


import research_policy as policy
import research_planner as planner

VALID_VERDICTS = ("DEEPEN", "EXTEND", "DIAGNOSE", "PARK", "PIVOT", "KILL", "REFRAME") + policy.NEW_VERDICTS
VALID_STAGES = ("A", "B")
VALID_TIERS = (1, 2, 3)
VALID_PARK_REASONS = ("slice_highlight", "underpowered_sample", "positive_mean_trend", "other")
DEFAULT_RESERVE_CAPACITY = 8
VALID_HITL_ACTIONS = (
    "guide",
    "prioritize",
    "prune",
    "request_stage_b",
    "promote_reserve",
    "resolve_reframe",
    "clear_block",
)

CLI_CHEAT_SHEET = (
    "### research_state.py CLI Quick Reference (do NOT inspect scripts/*.py source)\n"
    "- Batch register nodes (atomic, stdin): `add-nodes-batch --project-dir <DIR> --local --file - <<'EOF'` "
    "(JSON array; item keys mirror add-node flags with underscores)\n"
    "- Single node: `add-node --project-dir <DIR> --node-id <ID> --parent-id <PID> --title <T> --tier <1|2|3> --stage <A|B> "
    "--hypothesis <H> --bottleneck <B> --expected-signature <E> --falsification <F> --method-family <M> "
    "--exploration-track <new_mechanism|incubation|cross_branch|high_risk|refutation> --config-json <JSON> "
    "--supporting-stage-a-node <ID> --plan-id <ID> --repeat-reason <R>`\n"
    "- Batch record reviews (atomic, stdin): `record-review-batch --project-dir <DIR> --local --file - <<'EOF'` "
    "(JSON array; zero stray files on error, deferred reserve eviction)\n"
    "- Single review: `record-review --project-dir <DIR> --wave <W> --node-id <ID> --verdict <V> "
    "--approve-stage-b --fidelity-verified --scores-json <JSON> --rationale <R> --directive <D> "
    "--park-reason <P> --reopen-trigger <T> --park-priority <N> --pareto-override-reason <R> --reject-graduation-reason <R>`\n"
    "- Targeted history lookup (read-only): `query --project-dir <DIR> --nodes <A,B> --family <F> --keyword <K> "
    "--top-stage-e <K> --include-reviews --max-chars <N> --format <text|json>`\n"
    "- Gates & runtime: `check-stage-b --project-dir <DIR> --node-id <ID>`, `check-stage-e --project-dir <DIR> --node-id <ID> --domains <D>`, "
    "`check-stage-c --project-dir <DIR> --node-id <ID> --domains <D>`, `reopen-node --project-dir <DIR> --node-id <ID> --rationale <R>`, "
    "`runtime set --project-dir <DIR> --phase WAITING --wave <W> --active-run-ids <IDS> --active-nodes <NIDS>`, "
    "`append-journal --project-dir <DIR> --heading <H> --body <B>`"
)

MINIMIZE_SLICE_HINTS = (
    "loss",
    "ece",
    "nll",
    "brier",
    "err",
    "error",
    "gap",
    "latency",
    "vram",
    "mem",
    "steps",
    "time",
    "ppl",
    "perplexity",
    "bpb",
    "fid",
    "mae",
    "mse",
    "rmse",
    "fpr",
    "fnr",
    "eer",
)


def now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def ar_paths(bridge: NASBridge) -> Dict[str, str]:
    root = bridge.join(".autoresearch")
    return {
        "root": root,
        "spec": posixpath.join(root, "spec.json"),
        "tree": posixpath.join(root, "tree.json"),
        "ledger": posixpath.join(root, "ledger.tsv"),
        "journal": posixpath.join(root, "journal.md"),
        "literature": posixpath.join(root, "literature"),
        "reviews": posixpath.join(root, "reviews"),
        "runtime": posixpath.join(root, "runtime", "state.json"),
        "mission": posixpath.join(root, "mission.md"),
        "human_directives": posixpath.join(root, "human_directives.json"),
        "zh_cache": posixpath.join(root, "zh_cache.json"),
    }


def load_human_directives(bridge: NASBridge, paths: Dict[str, str]) -> Dict[str, Any]:
    """Load NAS-persisted Human-in-the-Loop directives safely."""
    dpath = paths.get("human_directives") or posixpath.join(paths["root"], "human_directives.json")
    raw = bridge.read_json(dpath, default={"version": 1, "directives": []})
    if not isinstance(raw, dict):
        raw = {"version": 1, "directives": []}
    items = raw.get("directives")
    if not isinstance(items, list):
        items = []
    return {
        "version": int(raw.get("version", 1) or 1),
        "updated_at": str(raw.get("updated_at") or ""),
        "directives": [d for d in items if isinstance(d, dict)],
    }


def save_human_directives(
    bridge: NASBridge, paths: Dict[str, str], data: Dict[str, Any]
) -> None:
    dpath = paths.get("human_directives") or posixpath.join(paths["root"], "human_directives.json")
    data["version"] = int(data.get("version", 1) or 1)
    data["updated_at"] = now_iso()
    bridge.write_json_atomic(dpath, data)


def get_active_human_directives(
    bridge: NASBridge, paths: Dict[str, str], unconsumed_only: bool = False
) -> List[Dict[str, Any]]:
    data = load_human_directives(bridge, paths)
    out = []  # type: List[Dict[str, Any]]
    for d in data.get("directives", []):
        if str(d.get("status") or "active") != "active":
            continue
        if unconsumed_only and d.get("consumed_wave") is not None:
            continue
        out.append(d)
    return out


def add_human_directive(
    bridge: NASBridge,
    paths: Dict[str, str],
    spec: Dict[str, Any],
    tree: Dict[str, Any],
    action: str,
    text: str,
    node_id: str = "",
    priority: str = "high",
    sticky: bool = False,
) -> Dict[str, Any]:
    """Record a Human-in-the-Loop directive on NAS and apply safe deterministic state updates."""
    act = (action or "guide").strip().lower()
    if act not in VALID_HITL_ACTIONS:
        raise ValueError("Invalid HITL action '{}'. Allowed: {}".format(act, VALID_HITL_ACTIONS))

    nid = (node_id or "").strip()
    nodes = tree.get("nodes", {}) or {}
    if nid and nid not in nodes:
        raise ValueError("node_id '{}' not found in tree.json.".format(nid))

    prio = "normal" if str(priority or "").strip().lower() == "normal" else "high"
    clean_text = (text or "").strip()
    if act == "guide" and not clean_text:
        raise ValueError("Directive text is required for action 'guide'.")

    ts = now_iso()
    tree_changed = False

    if act == "promote_reserve":
        if not nid:
            raise ValueError("node_id is required for action 'promote_reserve'.")
        node = nodes[nid]
        st = str(node.get("status") or "")
        if st not in ("parked", "evicted_from_reserve", "revisiting"):
            raise ValueError(
                "Node '{}' has status '{}' (only 'parked', 'evicted_from_reserve', or 'revisiting' can be promoted).".format(
                    nid, st
                )
            )
        rationale = clean_text or "Promoted from Reserve Pool by human via Web UI."
        if st in ("parked", "evicted_from_reserve"):
            node["status"] = "revisiting"
            node["revisit_count"] = int(node.get("revisit_count", 0) or 0) + 1
            node["critic_verdict"] = "DIAGNOSE"
        node["human_priority"] = True
        node["human_override"] = True
        node["reopen_rationale"] = rationale
        node["human_note"] = rationale
        node.setdefault("human_notes", []).append(
            {"timestamp": ts, "action": act, "priority": prio, "text": rationale}
        )
        node["strikes"] = 0
        node["updated_at"] = ts
        tree_changed = True
    elif act == "prioritize":
        if not nid:
            raise ValueError("node_id is required for action 'prioritize'.")
        node = nodes[nid]
        msg = clean_text or "Prioritized by human via Web UI."
        if str(node.get("status") or "") in ("parked", "evicted_from_reserve"):
            node["status"] = "revisiting"
            node["revisit_count"] = int(node.get("revisit_count", 0) or 0) + 1
            node["critic_verdict"] = "DIAGNOSE"
            node["reopen_rationale"] = msg
        node["human_priority"] = True
        node["strikes"] = 0
        node["human_note"] = msg
        node.setdefault("human_notes", []).append(
            {"timestamp": ts, "action": act, "priority": prio, "text": msg}
        )
        node["updated_at"] = ts
        tree_changed = True
    elif act == "prune":
        if not nid:
            raise ValueError("node_id is required for action 'prune'.")
        node = nodes[nid]
        if node.get("is_baseline"):
            raise ValueError("Baseline node '{}' cannot be pruned.".format(nid))
        msg = clean_text or "Pruned by human via Web UI."
        node["status"] = "pruned"
        node["critic_verdict"] = "KILL"
        node["human_priority"] = False
        node["human_note"] = msg
        node.setdefault("human_notes", []).append(
            {"timestamp": ts, "action": act, "priority": prio, "text": msg}
        )
        node["updated_at"] = ts
        tree_changed = True
    elif act == "request_stage_b":
        if not nid:
            raise ValueError("node_id is required for action 'request_stage_b'.")
        node = nodes[nid]
        msg = clean_text or "Human requested Stage-B evaluation review (subject to eval locks & Stage-B gate)."
        node["human_stage_b_requested"] = True
        node["human_priority"] = True
        node["human_note"] = msg
        node.setdefault("human_notes", []).append(
            {"timestamp": ts, "action": act, "priority": prio, "text": msg}
        )
        node["updated_at"] = ts
        tree_changed = True
    elif act == "resolve_reframe":
        rt = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
        if str(rt.get("phase") or "") != "REFRAME_ALERT":
            raise ValueError("Runtime phase is '{}' (not REFRAME_ALERT).".format(rt.get("phase")))
        rt["last_reframe_resolved"] = {
            "timestamp": ts,
            "node_id": rt.get("reframe_node_id", ""),
            "rationale": rt.get("reframe_rationale", ""),
            "human_note": clean_text or "Resolved by human via Web UI.",
        }
        rt["phase"] = "IDLE"
        rt["reframe_node_id"] = ""
        rt["reframe_rationale"] = ""
        rt["updated_at"] = ts
        bridge.write_json_atomic(paths["runtime"], rt)
    elif act == "clear_block":
        rt = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
        phase = str(rt.get("phase") or "")
        if not phase.startswith("BLOCKED"):
            raise ValueError("Runtime phase is '{}' (not BLOCKED_*).".format(phase))
        if phase == "BLOCKED_EVAL_TAMPER":
            eval_ok, eval_issues = verify_eval_locks(bridge, spec)
            if not eval_ok:
                raise ValueError(
                    "Cannot clear BLOCKED_EVAL_TAMPER while locked eval checks fail: {}".format(
                        "; ".join(eval_issues)
                    )
                )
        rt["last_block_resolved"] = {
            "timestamp": ts,
            "previous_phase": phase,
            "block_reason": rt.get("block_reason", ""),
            "human_note": clean_text or "Cleared by human via Web UI.",
        }
        rt["phase"] = "IDLE"
        rt["block_reason"] = ""
        rt["updated_at"] = ts
        bridge.write_json_atomic(paths["runtime"], rt)
    elif act == "guide":
        if nid:
            node = nodes[nid]
            node["human_note"] = clean_text
            node.setdefault("human_notes", []).append(
                {"timestamp": ts, "action": act, "priority": prio, "text": clean_text}
            )
            node["updated_at"] = ts
            tree_changed = True

    if tree_changed:
        tree["updated_at"] = ts
        bridge.write_json_atomic(paths["tree"], tree)
        render_all_docs(bridge, spec, tree)

    directive_id = "hitl-{}-{}".format(ts.replace(":", "").replace("-", ""), uuid.uuid4().hex[:6])
    record = {
        "id": directive_id,
        "created_at": ts,
        "updated_at": ts,
        "scope": "node" if nid else "global",
        "node_id": nid,
        "action": act,
        "priority": prio,
        "sticky": bool(sticky),
        "text": clean_text or act,
        "status": "active",
        "consumed_wave": None,
        "consumed_at": "",
    }
    store = load_human_directives(bridge, paths)
    store.setdefault("directives", []).append(record)
    save_human_directives(bridge, paths, store)

    bridge.append_text(
        paths["journal"],
        "\n## [HITL] {} ({})\n- Action: `{}` | Target: `{}` | Priority: `{}`\n- Instruction: {}\n".format(
            ts, directive_id, act, nid or "GLOBAL", prio, record["text"]
        ),
    )
    return record


def update_human_directive_status(
    bridge: NASBridge, paths: Dict[str, str], directive_id: str, new_status: str
) -> Dict[str, Any]:
    target_status = (new_status or "").strip().lower()
    if target_status not in ("active", "cancelled", "consumed"):
        raise ValueError("Invalid directive status '{}'.".format(new_status))
    store = load_human_directives(bridge, paths)
    for d in store.get("directives", []):
        if d.get("id") == directive_id:
            d["status"] = target_status
            if target_status == "active":
                d["consumed_wave"] = None
                d["consumed_at"] = ""
            d["updated_at"] = now_iso()
            save_human_directives(bridge, paths, store)
            return d
    raise ValueError("Directive '{}' not found.".format(directive_id))


def mark_human_directives_consumed(
    bridge: NASBridge,
    paths: Dict[str, str],
    wave: int,
    directive_ids: Optional[List[str]] = None,
) -> int:
    store = load_human_directives(bridge, paths)
    id_set = set(directive_ids) if directive_ids is not None else None
    changed = 0
    ts = now_iso()
    for d in store.get("directives", []):
        if str(d.get("status") or "active") != "active":
            continue
        if id_set is not None and d.get("id") not in id_set:
            continue
        if d.get("consumed_wave") is None:
            d["consumed_wave"] = int(wave)
            d["consumed_at"] = ts
            if not d.get("sticky"):
                d["status"] = "consumed"
            d["updated_at"] = ts
            changed += 1
    if changed:
        save_human_directives(bridge, paths, store)
    return changed


def format_human_directives_block(bridge: NASBridge, paths: Dict[str, str]) -> str:
    active = get_active_human_directives(bridge, paths, unconsumed_only=False)
    if not active:
        return ""
    lines = ["## BINDING HUMAN-IN-THE-LOOP (HITL) DIRECTIVES (HIGHEST PRIORITY)"]
    for d in active:
        target = d.get("node_id") or "GLOBAL"
        sticky_tag = " [STICKY]" if d.get("sticky") else ""
        consumed_tag = (
            " (injected wave {})".format(d.get("consumed_wave"))
            if d.get("consumed_wave") is not None
            else " [PENDING NEXT WAVE]"
        )
        lines.append(
            "- **[{prio} | {act} | target=`{tgt}`{sticky}{cons}]** {txt}".format(
                prio=str(d.get("priority") or "high").upper(),
                act=d.get("action") or "guide",
                tgt=target,
                sticky=sticky_tag,
                cons=consumed_tag,
                txt=str(d.get("text") or "").replace("\n", " "),
            )
        )
    return "\n".join(lines)


def metric_delta(value: float, baseline: float, direction: str) -> float:
    """Positive delta always means IMPROVEMENT regardless of maximize/minimize."""
    if direction == "minimize":
        return float(baseline) - float(value)
    return float(value) - float(baseline)


def slice_direction(slice_name: str) -> str:
    low = slice_name.lower()
    # visual_ablation_drop: larger drop when image is masked = stronger genuine vision use
    if "ablation_drop" in low:
        return "maximize"
    for hint in MINIMIZE_SLICE_HINTS:
        if hint in low:
            return "minimize"
    return "maximize"


def normalize_runtime(state: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure runtime uses canonical `active_run_ids` list while preserving legacy compatibility."""
    runs = []  # type: List[str]
    raw_list = state.get("active_run_ids")
    if isinstance(raw_list, list):
        for r in raw_list:
            rs = str(r or "").strip()
            if rs and rs not in runs:
                runs.append(rs)
    legacy = str(state.get("active_run_id") or "").strip()
    if legacy and legacy not in runs:
        runs.append(legacy)
    state["active_run_ids"] = runs
    state["active_run_id"] = runs[0] if runs else ""
    if "completed_wave_runs" not in state or not isinstance(state.get("completed_wave_runs"), list):
        state["completed_wave_runs"] = []
    if "node_repair_counts" not in state or not isinstance(state.get("node_repair_counts"), dict):
        state["node_repair_counts"] = {}
    return state


def verify_eval_locks(
    bridge: NASBridge, spec: Dict[str, Any]
) -> Tuple[bool, List[str]]:
    """Verify SHA256 hashes of all locked evaluation/split files on NAS."""
    locks = spec.get("eval_locks", {})
    repo_dir = spec.get("repo_dir", bridge.join("repo"))
    if not locks:
        return True, ["No eval_locks configured in spec.json (warning: consider locking eval files)."]

    issues = []  # type: List[str]
    for rel_path, expected_hash in sorted(locks.items()):
        full_path = (
            rel_path
            if rel_path.startswith("/")
            else posixpath.join(repo_dir, rel_path)
        )
        if not bridge.isfile(full_path):
            issues.append("MISSING locked eval file: {}".format(full_path))
            continue
        try:
            actual = bridge.sha256_file(full_path)
        except Exception as exc:
            issues.append("HASH_ERROR for {}: {}".format(full_path, exc))
            continue
        if actual != expected_hash:
            issues.append(
                "MODIFIED locked eval file {}: expected {}..., got {}...".format(
                    rel_path, expected_hash[:12], actual[:12]
                )
            )
    return len(issues) == 0, issues


def detect_grokking_or_unconverged(
    metrics: Dict[str, Any], diagnostics: Dict[str, Any]
) -> Tuple[bool, List[str]]:
    """Detect BOTH late-improving curves AND silent pre-grokking cleanup-phase precursors."""
    reasons = []  # type: List[str]
    epochs = metrics.get("epochs_completed")
    best_epoch = metrics.get("best_epoch")
    if (
        isinstance(epochs, (int, float))
        and isinstance(best_epoch, (int, float))
        and epochs > 0
    ):
        ratio = float(best_epoch) / float(epochs)
        if ratio >= 0.85:
            reasons.append(
                "best_epoch ({}) is at {:.0%} of epochs_completed ({}): model still improving or entering late inflection.".format(
                    best_epoch, ratio, epochs
                )
            )

    late_slope = str(diagnostics.get("late_slope") or "").lower()
    if late_slope == "improving":
        reasons.append("diagnostics.late_slope == 'improving' (unconverged tail).")

    # Silent pre-grokking Check 1: continuous loss/margin improving while discrete acc/mAP looks flat
    cont_slope = str(
        diagnostics.get("continuous_proxy_late_slope")
        or diagnostics.get("val_loss_late_slope")
        or diagnostics.get("margin_late_slope")
        or ""
    ).lower()
    if cont_slope == "improving":
        reasons.append(
            "Silent pre-grokking precursor: continuous proxy (val_loss/margin) is still improving even if discrete metric appears flat."
        )

    # Silent pre-grokking Check 2: saturated train loss / high train-val gap with active weight_norm or rank drift
    train_loss = metrics.get("train_loss")
    val_loss = metrics.get("val_loss")
    train_saturated = False
    if isinstance(train_loss, (int, float)) and float(train_loss) <= 0.15:
        train_saturated = True
    if (
        isinstance(train_loss, (int, float))
        and isinstance(val_loss, (int, float))
        and (float(val_loss) - float(train_loss)) >= 0.2
    ):
        train_saturated = True

    wn_drift = diagnostics.get("weight_norm_change_pct")
    if isinstance(wn_drift, (int, float)) and abs(float(wn_drift)) >= 0.03 and train_saturated:
        reasons.append(
            "Silent pre-grokking cleanup phase: weight_norm drifted {:+.1%} in late epochs while train loss saturated (do not kill prematurely; consider EXTEND).".format(
                float(wn_drift)
            )
        )

    rank_drift = diagnostics.get("rank_change_pct")
    if isinstance(rank_drift, (int, float)) and abs(float(rank_drift)) >= 0.05 and train_saturated:
        reasons.append(
            "Silent pre-grokking representation shift: effective_rank drifted {:+.1%} in late epochs under saturated train loss.".format(
                float(rank_drift)
            )
        )

    grok = diagnostics.get("grokking_signals")
    if isinstance(grok, dict) and grok.get("suspected"):
        reasons.append(
            "diagnostics.grokking_signals.suspected == true ({})".format(
                grok.get("note", "phase-transition precursor observed")
            )
        )
    elif grok is True:
        reasons.append("diagnostics.grokking_signals == true")

    return len(reasons) > 0, reasons


def detect_serendipity(
    diagnostics: Dict[str, Any], explicit_note: str = ""
) -> Tuple[bool, str]:
    """Detect unexpected major gains on secondary axes (OOD, calibration, efficiency, universal SOTA flaws)."""
    if explicit_note.strip():
        return True, explicit_note.strip()
    ser = diagnostics.get("serendipity")
    if isinstance(ser, dict) and ser.get("detected"):
        axis = str(ser.get("axis") or "secondary_axis")
        mag = str(ser.get("magnitude") or "")
        note = str(ser.get("note") or "")
        detail = "{}: {} {}".format(axis, mag, note).strip()
        return True, detail
    if ser is True:
        return True, "diagnostics.serendipity == true"
    return False, ""


def find_stage_a_baseline(
    tree: Dict[str, Any], primary_key: str
) -> Optional[float]:
    nodes = tree.get("nodes", {})
    for preferred in ("baseline_stage_a", "baseline"):
        node = nodes.get(preferred)
        if node and node.get("metrics") and primary_key in node["metrics"]:
            val = node["metrics"][primary_key]
            if isinstance(val, (int, float)):
                return float(val)
    for node in nodes.values():
        if (
            node.get("is_baseline")
            and node.get("stage") == "A"
            and node.get("metrics")
            and primary_key in node["metrics"]
        ):
            return float(node["metrics"][primary_key])
    return None


def find_stage_b_baseline(
    tree: Dict[str, Any], primary_key: str
) -> Optional[float]:
    nodes = tree.get("nodes", {})
    for preferred in ("baseline_stage_b", "baseline"):
        node = nodes.get(preferred)
        if (
            node
            and node.get("stage") == "B"
            and node.get("metrics")
            and primary_key in node["metrics"]
        ):
            return float(node["metrics"][primary_key])
    for node in nodes.values():
        if (
            node.get("is_baseline")
            and node.get("stage") == "B"
            and node.get("metrics")
            and primary_key in node["metrics"]
        ):
            return float(node["metrics"][primary_key])
    return None


def compute_slice_champions(
    tree: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Find the best node for every numeric diagnostic slice to surface Cross-Branch Synthesis."""
    champs = {}  # type: Dict[str, Dict[str, Any]]
    for nid, n in tree.get("nodes", {}).items():
        if n.get("status") in ("crash", "pending"):
            continue
        sm = n.get("slice_metrics") or {}
        if not isinstance(sm, dict):
            continue
        for k, v in sm.items():
            if not isinstance(v, (int, float)):
                continue
            direction = slice_direction(k)
            val = float(v)
            prev = champs.get(k)
            if prev is None or metric_delta(val, prev["value"], direction) > 0.0:
                champs[k] = {
                    "node_id": nid,
                    "stage": n.get("stage", "A"),
                    "value": val,
                    "direction": direction,
                    "verdict": n.get("critic_verdict") or n.get("status", ""),
                }
    return champs


def get_active_frontier_nodes(tree: Dict[str, Any]) -> List[str]:
    """Return non-baseline frontier LEAF nodes (or unreviewed/pending nodes) still representing live work.

    Internal ancestors that have already spawned children are NOT counted as active frontier
    leaves—otherwise a single historical DEEPEN parent would keep the Reserve Pool hidden forever!
    """
    nodes = tree.get("nodes", {})
    parents_with_children = set()
    for n in nodes.values():
        pid = n.get("parent_id")
        if pid:
            parents_with_children.add(pid)

    active = []  # type: List[str]
    for nid, n in nodes.items():
        if n.get("is_baseline"):
            continue
        status = str(n.get("status") or "")
        verdict = str(n.get("critic_verdict") or "").upper()
        if status in (
            "pruned",
            "pivoted",
            "parked",
            "evicted_from_reserve",
            "reframe_alert",
            "revisited_expanded",
            "crash",
        ):
            continue
        if status in ("pending", "revisiting"):
            active.append(nid)
            continue
        if status in ("completed", "keep", "milestone"):
            # Unreviewed completed nodes always count as active work
            if not verdict:
                active.append(nid)
            # Only LEAF nodes with forward verdicts (no children spawned yet) remain on the active frontier
            elif verdict in ("DEEPEN", "EXTEND", "DIAGNOSE", "EXPLORE", "INCUBATE") and nid not in parents_with_children:
                active.append(nid)
    return active


def get_reserve_pool_nodes(tree: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return currently parked nodes sorted by descending park_priority then recency."""
    parked = []  # type: List[Dict[str, Any]]
    for n in tree.get("nodes", {}).values():
        if n.get("status") == "parked":
            parked.append(n)
    parked.sort(
        key=lambda x: (
            float(x.get("park_priority", 3.0) or 3.0),
            str(x.get("updated_at") or ""),
        ),
        reverse=True,
    )
    return parked


def _find_baseline_node(
    tree: Dict[str, Any], stage: str = "A"
) -> Optional[Dict[str, Any]]:
    nodes = tree.get("nodes", {}) or {}
    preferred = ("baseline_stage_a", "baseline") if stage == "A" else ("baseline_stage_b", "baseline")
    for name in preferred:
        node = nodes.get(name)
        if node and (node.get("metrics") or node.get("slice_metrics")):
            if stage == "A" or node.get("stage") == "B":
                return node
    for node in nodes.values():
        if node.get("is_baseline") and str(node.get("stage") or "A").upper() == stage.upper():
            return node
    return None


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def evaluate_pareto_protection(
    spec: Dict[str, Any], tree: Dict[str, Any], node: Dict[str, Any]
) -> Dict[str, Any]:
    """Return whether a candidate qualifies for Pareto protection against premature KILL."""
    reasons = []  # type: List[str]
    if not node or node.get("is_baseline"):
        return {"protected": False, "catastrophic": False, "reasons": []}
    diag = node.get("diagnostics") or {}
    stab = diag.get("stability") if isinstance(diag, dict) else {}
    if str(node.get("status") or "") == "crash" or (isinstance(stab, dict) and stab.get("catastrophic_collapse")):
        return {"protected": False, "catastrophic": True, "reasons": []}

    stage = str(node.get("stage") or "A").upper()
    base_node = _find_baseline_node(tree, stage=stage)
    primary_key = spec.get("primary_metric", "primary_metric")
    direction = spec.get("direction", "maximize")

    metrics = node.get("metrics") or {}
    base_metrics = (base_node or {}).get("metrics") or {}
    val = metrics.get(primary_key, metrics.get("primary_metric"))
    base_val = base_metrics.get(primary_key, base_metrics.get("primary_metric"))
    if val is not None and not _is_finite_number(val):
        return {"protected": False, "catastrophic": True, "reasons": []}
    collapse_tol = max(0.05, 5.0 * float(spec.get("stage_a_max_primary_drop", 0.005) or 0.005))
    if _is_finite_number(val) and _is_finite_number(base_val):
        imp = metric_delta(float(val), float(base_val), direction)
        if -imp > collapse_tol:
            return {"protected": False, "catastrophic": True, "reasons": []}

    def _is_clear_gain(cand_v: float, base_v: float, metric_dir: str) -> Optional[float]:
        imp = metric_delta(cand_v, base_v, metric_dir)
        if imp <= 0.0:
            return None
        abs_b = abs(base_v)
        if (imp >= 0.002 and (abs_b <= 2.0 or imp / abs_b >= 0.005)) or (abs_b > 1e-9 and imp / abs_b >= 0.01):
            return imp
        return None

    slices = node.get("slice_metrics") or {}
    base_slices = (base_node or {}).get("slice_metrics") or {}
    for sec in spec.get("secondary_metrics") or []:
        c_v = metrics.get(sec, slices.get(sec))
        b_v = base_metrics.get(sec, base_slices.get(sec))
        if _is_finite_number(c_v) and _is_finite_number(b_v):
            d = slice_direction(str(sec))
            imp = _is_clear_gain(float(c_v), float(b_v), d)
            if imp is not None:
                reasons.append("secondary {} (+{:.4f})".format(sec, imp))

    if isinstance(slices, dict) and isinstance(base_slices, dict):
        for sk, c_v in sorted(slices.items()):
            b_v = base_slices.get(sk)
            if _is_finite_number(c_v) and _is_finite_number(b_v):
                d = slice_direction(str(sk))
                imp = _is_clear_gain(float(c_v), float(b_v), d)
                if imp is not None:
                    reasons.append("slice {} (+{:.4f})".format(sk, imp))

    se = node.get("stage_e") or {}
    if isinstance(se, dict):
        if se.get("signals"):
            reasons.append("stage_e signals={}".format(se.get("signals")))
        gains = se.get("gains") or {}
        if isinstance(gains, dict):
            for gk, gv in sorted(gains.items()):
                if _is_finite_number(gv) and float(gv) >= 0.005:
                    reasons.append("stage_e {} (+{:.4f})".format(gk, float(gv)))

    if node.get("serendipity_flag"):
        reasons.append("serendipity_flag")

    # Deduplicate preserving order
    uniq = []  # type: List[str]
    for r in reasons:
        if r not in uniq:
            uniq.append(r)
    return {"protected": bool(uniq), "catastrophic": False, "reasons": uniq}


def _is_strictly_dominated(
    cand: Dict[str, Any],
    peers: List[Dict[str, Any]],
    spec: Optional[Dict[str, Any]],
) -> bool:
    """Return True if another live/parked same-stage peer is strictly better on all comparable objectives."""
    if not spec:
        return False
    primary_key = spec.get("primary_metric", "primary_metric")
    direction = spec.get("direction", "maximize")
    sec_keys = list(spec.get("secondary_metrics") or [])
    axes = [(primary_key, direction)] + [(str(k), slice_direction(str(k))) for k in sec_keys]
    use_stage_e = str(spec.get("research_mode") or "") == "aggressive"
    cand_se = cand.get("stage_e") if isinstance(cand.get("stage_e"), dict) else {}
    cand_se_gains = cand_se.get("gains") if isinstance(cand_se.get("gains"), dict) else {}
    has_cand_se = use_stage_e and any(
        _is_finite_number(cand_se_gains.get(k)) for k in ("macro_bacc", "macro_auroc", "worst_domain")
    )

    c_metrics = cand.get("metrics") or {}
    c_slices = cand.get("slice_metrics") or {}
    cid = cand.get("node_id")
    c_stage = str(cand.get("stage") or "A").upper()

    for peer in peers:
        if peer.get("node_id") == cid or peer.get("is_baseline"):
            continue
        if str(peer.get("stage") or "A").upper() != c_stage:
            continue
        if str(peer.get("status") or "") in ("pruned", "crash", "evicted_from_reserve", "reframe_alert"):
            continue
        peer_se = peer.get("stage_e") if isinstance(peer.get("stage_e"), dict) else {}
        peer_se_gains = peer_se.get("gains") if isinstance(peer_se.get("gains"), dict) else {}
        if has_cand_se and not any(
            _is_finite_number(peer_se_gains.get(k)) for k in ("macro_bacc", "macro_auroc", "worst_domain")
        ):
            # A peer without Stage-E evidence cannot strictly dominate a candidate with Stage-E gains.
            continue
        p_metrics = peer.get("metrics") or {}
        p_slices = peer.get("slice_metrics") or {}

        comparable = 0
        strictly_better = 0
        worse = False
        for key, ax_dir in axes:
            cv = c_metrics.get(key, c_slices.get(key))
            pv = p_metrics.get(key, p_slices.get(key))
            if not _is_finite_number(cv) or not _is_finite_number(pv):
                continue
            comparable += 1
            diff = metric_delta(float(pv), float(cv), ax_dir)
            if diff < -1e-6:
                worse = True
                break
            if diff > 1e-4:
                strictly_better += 1
        if not worse and has_cand_se:
            for se_key in ("macro_bacc", "macro_auroc", "worst_domain"):
                cv = cand_se_gains.get(se_key)
                pv = peer_se_gains.get(se_key)
                if not _is_finite_number(cv) or not _is_finite_number(pv):
                    continue
                comparable += 1
                diff = float(pv) - float(cv)
                if diff < -1e-6:
                    worse = True
                    break
                if diff > 1e-4:
                    strictly_better += 1
        if not worse and comparable > 0 and strictly_better > 0:
            return True
    return False


def enforce_reserve_capacity(
    tree: Dict[str, Any],
    capacity: int = DEFAULT_RESERVE_CAPACITY,
    spec: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Keep at most `capacity` highest-priority parked nodes; protect graduation_ready and evict dominated first."""
    parked = get_reserve_pool_nodes(tree)
    evicted = []  # type: List[str]
    if len(parked) <= capacity:
        return evicted
    peers = list((tree.get("nodes") or {}).values())
    grad_ids = set(
        policy.evaluate_graduation_candidates(tree, spec or {}, 999999).get("graduation_ready_ids", [])
    )
    ranked = sorted(
        parked,
        key=lambda x: (
            1 if str(x.get("node_id") or "") in grad_ids else 0,
            0 if _is_strictly_dominated(x, peers, spec) else 1,
            float(x.get("park_priority", 3.0) or 3.0),
            str(x.get("updated_at") or ""),
        ),
        reverse=True,
    )
    for overflow in ranked[capacity:]:
        overflow["status"] = "evicted_from_reserve"
        overflow["updated_at"] = now_iso()
        evicted.append(str(overflow.get("node_id")))
    return evicted


def check_stage_b_gate(
    bridge: NASBridge,
    spec: Dict[str, Any],
    tree: Dict[str, Any],
    node_id: str,
    allow_baseline: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    """Hard programmatic gate enforcing Stage-A (or Scaling-Slope) evidence before Stage-B."""
    nodes = tree.get("nodes", {})
    report = {
        "node_id": node_id,
        "passed": False,
        "checks": {},
        "reasons": [],
    }  # type: Dict[str, Any]

    eval_ok, eval_issues = verify_eval_locks(bridge, spec)
    report["checks"]["eval_integrity"] = eval_ok
    if not eval_ok:
        report["reasons"].extend(eval_issues)

    if allow_baseline:
        report["checks"]["stage_a_support"] = True
        report["checks"]["stage_a_evidence"] = True
        report["checks"]["critic_deepen_approval"] = True
        report["passed"] = eval_ok
        if eval_ok:
            report["reasons"].append("Stage-B baseline permitted with intact eval locks.")
        return report["passed"], report

    if node_id not in nodes:
        report["reasons"].append(
            "Supporting Stage-A node '{}' does not exist in tree.json.".format(node_id)
        )
        return False, report

    target = nodes[node_id]
    support_id = None  # type: Optional[str]
    if target.get("stage") == "A":
        support_id = node_id
    elif target.get("supporting_stage_a_node"):
        support_id = str(target["supporting_stage_a_node"])
    else:
        cur = target.get("parent_id")
        visited = set()
        while cur and cur not in visited and cur in nodes:
            visited.add(cur)
            if nodes[cur].get("stage") == "A" and not nodes[cur].get("is_baseline"):
                support_id = cur
                break
            cur = nodes[cur].get("parent_id")

    if not support_id or support_id not in nodes:
        report["checks"]["stage_a_support"] = False
        report["reasons"].append(
            "BLOCKED: No completed non-baseline Stage-A small-scale pilot node found supporting '{}'.".format(
                node_id
            )
        )
        return False, report

    support = nodes[support_id]
    report["supporting_stage_a_node"] = support_id
    if support.get("status") not in ("completed", "keep", "milestone"):
        report["checks"]["stage_a_support"] = False
        report["reasons"].append(
            "BLOCKED: Stage-A node '{}' has status '{}' (must be completed/keep/milestone).".format(
                support_id, support.get("status")
            )
        )
        return False, report
    report["checks"]["stage_a_support"] = True

    # Check 2: Supporting empirical evidence via ANY of 3 valid scientific channels:
    #   (a) Primary metric gain >= stage_a_min_gain
    #   (b) Targeted failure-slice gain within primary-metric drop tolerance
    #   (c) Verified Scaling-Slope evidence (scale-inverted high-ceiling Tier-1 mechanism)
    primary_key = spec.get("primary_metric", "primary_metric")
    direction = spec.get("direction", "maximize")
    min_gain = float(spec.get("stage_a_min_gain", 0.0))
    max_drop = float(spec.get("stage_a_max_primary_drop", 0.005))

    metrics = support.get("metrics") or {}
    val = metrics.get(primary_key)
    if val is None and "primary_metric" in metrics:
        val = metrics["primary_metric"]
    base_val = find_stage_a_baseline(tree, primary_key)
    if base_val is None:
        base_val = find_stage_a_baseline(tree, "primary_metric")

    slice_ev = str(support.get("slice_evidence") or "").strip()
    scaling_ev = str(support.get("scaling_evidence") or "").strip()
    evidence_ok = False
    collapse_tol = max(0.05, 5.0 * abs(max_drop))
    if _is_finite_number(val) and _is_finite_number(base_val):
        delta = metric_delta(float(val), float(base_val), direction)
        report["stage_a_delta"] = round(delta, 6)
        report["stage_a_value"] = float(val)
        report["stage_a_baseline"] = float(base_val)
        if delta >= min_gain:
            evidence_ok = True
            report["evidence_mode"] = "primary_metric_gain"
        elif slice_ev and delta >= -abs(max_drop):
            evidence_ok = True
            report["evidence_mode"] = "targeted_slice_evidence_within_tolerance"
        elif scaling_ev:
            evidence_ok = True
            report["evidence_mode"] = "scaling_slope_override"
            report["scaling_evidence"] = scaling_ev
        elif (
            spec.get("research_mode") == "aggressive"
            and support.get("fidelity_verified")
            and isinstance(support.get("stage_e"), dict)
            and delta >= -collapse_tol
        ):
            sched_cfg = policy.resolve_scheduling_config(spec)
            se = support["stage_e"]
            se_signals = list(se.get("signals") or [])
            se_gains = se.get("gains") if isinstance(se.get("gains"), dict) else {}
            mb = se_gains.get("macro_bacc")
            min_sig = int(sched_cfg.get("graduation_min_signals", 2))
            need_nonneg = bool(sched_cfg.get("graduation_require_nonnegative_primary", True))
            mb_ok = (not need_nonneg) or (_is_finite_number(mb) and float(mb) >= 0.0)
            if len(se_signals) >= min_sig and mb_ok:
                evidence_ok = True
                report["evidence_mode"] = "stage_e_graduation_evidence"
                report["stage_e_signals"] = se_signals
            else:
                report["reasons"].append(
                    "BLOCKED: Stage-A node '{}' delta={:+.5f} (val={}, baseline={}) did not meet stage_a_min_gain={}, "
                    "lacks qualifying slice_evidence within tolerance, has no scaling_evidence, and Stage-E signals={} "
                    "(macro_bacc={}) do not meet graduation policy (min_signals={}, require_nonnegative_primary={}).".format(
                        support_id, delta, val, base_val, min_gain, se_signals, mb, min_sig, need_nonneg
                    )
                )
        else:
            report["reasons"].append(
                "BLOCKED: Stage-A node '{}' delta={:+.5f} (val={}, baseline={}) did not meet stage_a_min_gain={}, "
                "lacks qualifying slice_evidence within tolerance, and has no scaling_evidence (run a 2-point scaling-slope probe if scale-inverted).".format(
                    support_id, delta, val, base_val, min_gain
                )
            )
    elif _is_finite_number(val) and not _is_finite_number(base_val):
        report["reasons"].append(
            "BLOCKED: No Stage-A baseline metric recorded yet. Complete baseline_stage_a before promoting to Stage-B."
        )
    else:
        report["reasons"].append(
            "BLOCKED: Stage-A node '{}' is missing finite primary metric '{}'.".format(
                support_id, primary_key
            )
        )
    report["checks"]["stage_a_evidence"] = evidence_ok

    diag = support.get("diagnostics") or {}
    stability = diag.get("stability") or {}
    if isinstance(stability, dict) and stability.get("catastrophic_collapse"):
        report["checks"]["stability"] = False
        report["reasons"].append(
            "BLOCKED: Stage-A node '{}' flagged catastrophic_collapse in diagnostics.".format(
                support_id
            )
        )
    else:
        report["checks"]["stability"] = True

    verdict = str(support.get("critic_verdict") or "").upper()
    approve_b = bool(support.get("approve_stage_b", False))
    critic_ok = (verdict == "DEEPEN") and approve_b
    report["checks"]["critic_deepen_approval"] = critic_ok
    if not critic_ok:
        report["reasons"].append(
            "BLOCKED: Stage-A node '{}' requires independent Critic verdict='DEEPEN' and approve_stage_b=true (currently verdict='{}', approve_stage_b={}).".format(
                support_id, verdict or "NONE", approve_b
            )
        )

    report["passed"] = all(report["checks"].values())
    if report["passed"]:
        report["reasons"].append(
            "PASSED ({}): Stage-A pilot '{}' verified; autonomous Stage-B promotion authorized.".format(
                report.get("evidence_mode", "verified"), support_id
            )
        )
    return report["passed"], report


def cmd_init(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    if bridge.isfile(paths["tree"]) and not getattr(args, "force", False):
        print(
            "BLOCKED: Project already initialized at {} (existing {} found). "
            "Refusing to overwrite existing solution tree & runtime state; pass --force ONLY if you intentionally want to reset.".format(
                bridge.project_dir, paths["tree"]
            ),
            file=sys.stderr,
        )
        return 2
    mission = bridge.read_text(paths["mission"], default="")
    _, meta, _, errors = parse_mission_frontmatter(mission)
    errors += policy.mode_issues(meta, daemon_args=args)
    if errors or not getattr(args, "research_mode", None):
        print("BLOCKED: confirm a matching research mode before init.", errors, file=sys.stderr)
        return 2
    repo_dir = (args.repo_dir or bridge.join("repo")).rstrip("/")

    for d in (
        paths["root"],
        paths["literature"],
        paths["reviews"],
        posixpath.dirname(paths["runtime"]),
        posixpath.join(paths["root"], "runtime", "notes"),
        posixpath.join(paths["root"], "runtime", "logs"),
        posixpath.join(repo_dir, "research"),
    ):
        bridge.mkdir_p(d)

    eval_locks = {}  # type: Dict[str, str]
    if args.eval_files:
        for item in args.eval_files.split(","):
            rel = item.strip()
            if not rel:
                continue
            full = rel if rel.startswith("/") else posixpath.join(repo_dir, rel)
            if not bridge.isfile(full):
                print(
                    "ERROR: Eval file to lock does not exist on NAS: {}".format(full),
                    file=sys.stderr,
                )
                return 2
            eval_locks[rel] = bridge.sha256_file(full)

    spec = {
        **policy.contract(meta, {}, now_iso(), 0),
        "schema_version": 3,
        "created_at": now_iso(),
        "title": args.title,
        "venue": args.venue,
        "domain": args.domain,
        "project_dir": bridge.project_dir,
        "repo_dir": repo_dir,
        "primary_metric": args.primary_metric,
        "direction": args.direction,
        "secondary_metrics": [
            x.strip() for x in (args.secondary_metrics or "").split(",") if x.strip()
        ],
        "stage_a_min_gain": float(args.stage_a_min_gain),
        "stage_a_max_primary_drop": float(args.stage_a_max_primary_drop),
        "epoch_policy": (
            "No hard artificial epoch truncation in Stage-A; scale down problem width "
            "(subset/backbone/single-seed) and allow full convergence so delayed breakthroughs / "
            "grokking (including silent cleanup phases with weight_norm/rank drift or improving "
            "continuous loss/margin) are not falsely killed. Early-stop only on unambiguous "
            "catastrophic collapse (NaN/divergence/OOM)."
        ),
        "novelty_policy": (
            "Problem-focused novelty audit: verify whether the target problem/bottleneck is "
            "already cleanly solved; borrowing, adapting, and improving mechanisms from adjacent "
            "fields is encouraged."
        ),
        "eval_locks": eval_locks,
        "github_repo": (args.github_repo or "").strip(),
        "github_tracking_branch": args.tracking_branch,
    }
    spec["scheduling"] = {
        k: v
        for k, v in policy.resolve_scheduling_config(spec, meta=meta).items()
        if k != "explore_gpu_reserve_effective"
    }
    if "stage_b_suites" in meta:
        spec["stage_b_suites"] = [e["raw"] for e in policy.parse_suite_entries(meta.get("stage_b_suites"))]
    if "stage_c_blind_suites" in meta:
        spec["stage_c_blind_suites"] = [e["raw"] for e in policy.parse_suite_entries(meta.get("stage_c_blind_suites"))]

    tree = {
        "schema_version": 2,
        "updated_at": now_iso(),
        "nodes": {
            "baseline_stage_a": {
                "node_id": "baseline_stage_a",
                "parent_id": None,
                "title": "Stage-A Fair Baseline",
                "tier": 1,
                "stage": "A",
                "is_baseline": True,
                "status": "pending",
                "hypothesis": "Establish clean, paired Stage-A small-scale reference baseline with full convergence.",
                "bottleneck": "Baseline reference",
                "expected_signature": "Reproducible Stage-A baseline metrics and diagnostics slices.",
                "falsification": "Evaluation script mismatch or unstable non-reproducible training.",
                "coupled_components": [],
                "calibration_bracket": "",
                "branch": "main",
                "commit": "",
                "run_ids": [],
                "run_history": [],
                "metrics": {},
                "diagnostics": {},
                "slice_metrics": {},
                "slice_evidence": "",
                "scaling_evidence": "",
                "serendipity_flag": False,
                "serendipity_note": "",
                "fidelity_verified": True,
                "critic_verdict": "",
                "approve_stage_b": False,
                "strikes": 0,
                "created_at": now_iso(),
                "updated_at": now_iso(),
            }
        },
        "reviews": [],
    }

    runtime = normalize_runtime(
        {
            "wave": 0,
            "phase": "IDLE",
            "active_run_ids": [],
            "active_run_id": "",
            "active_node_ids": [],
            "completed_wave_runs": [],
            "node_repair_counts": {},
            "consecutive_infra_errors": 0,
            "updated_at": now_iso(),
        }
    )

    bridge.write_json_atomic(paths["spec"], spec)
    bridge.write_json_atomic(paths["tree"], tree)
    bridge.write_json_atomic(paths["runtime"], runtime)
    if not bridge.isfile(paths["ledger"]):
        bridge.write_text_atomic(
            paths["ledger"],
            "timestamp\tnode_id\tparent_id\ttier\tstage\tstatus\trun_id\tepochs\tprimary_metric\tdelta_vs_base\tflags\tcritic_verdict\tnote\n",
        )
    if not bridge.isfile(paths["journal"]):
        bridge.write_text_atomic(
            paths["journal"],
            "# Research Journal: {}\n\nInitialized at {} (Venue: {}, Domain: {}).\n".format(
                args.title, now_iso(), args.venue, args.domain
            ),
        )

    render_all_docs(bridge, spec, tree)
    print(
        json.dumps(
            {
                "status": "initialized",
                "storage": "ssh-nas" if bridge.is_remote else "direct-nas",
                "project_dir": bridge.project_dir,
                "repo_dir": repo_dir,
                "eval_locks_count": len(eval_locks),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_verify_eval(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    ok, issues = verify_eval_locks(bridge, spec)
    print(json.dumps({"ok": ok, "issues": issues}, indent=2, ensure_ascii=False))
    return 0 if ok else 2


def _apply_add_node_item(
    bridge: NASBridge,
    paths: Dict[str, str],
    spec: Dict[str, Any],
    tree: Dict[str, Any],
    rt_wave: int,
    item: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[str]]:
    """Validate and register one node into an in-memory tree dict (shared by add-node & add-nodes-batch)."""
    warnings = []  # type: List[str]
    nodes = tree.get("nodes", {})
    node_id = str(getattr(item, "node_id", "") or "").strip()
    parent_id = str(getattr(item, "parent_id", "baseline_stage_a") or "")
    tier = int(getattr(item, "tier", 1))
    stage = str(getattr(item, "stage", "A") or "A").upper()
    is_baseline = bool(getattr(item, "is_baseline", False))
    supporting_stage_a_node = str(getattr(item, "supporting_stage_a_node", "") or "")
    tier3_reason = str(getattr(item, "tier3_reason", "") or "")
    method_family = str(getattr(item, "method_family", "") or "").strip()
    exploration_track = str(getattr(item, "exploration_track", "new_mechanism") or "new_mechanism").strip()
    config_json = getattr(item, "config_json", "")
    plan_id = str(getattr(item, "plan_id", "") or "").strip()
    repeat_reason = str(getattr(item, "repeat_reason", "") or "").strip()
    coupled_raw = getattr(item, "coupled_components", "")
    calib = str(getattr(item, "calibration_bracket", "") or "")

    if not node_id:
        return None, "ERROR: node_id is required.", warnings
    if tier not in VALID_TIERS:
        return None, "ERROR: tier must be in (1, 2, 3), got '{}'.".format(tier), warnings
    if stage not in VALID_STAGES:
        return None, "ERROR: stage must be 'A' or 'B', got '{}'.".format(stage), warnings
    if exploration_track not in planner.TRACKS:
        return None, "ERROR: exploration_track '{}' invalid.".format(exploration_track), warnings

    if node_id in nodes:
        return None, "ERROR: node_id '{}' already exists.".format(node_id), warnings
    if parent_id and parent_id not in nodes:
        return None, "ERROR: parent_id '{}' does not exist in tree.json.".format(parent_id), warnings

    if tier == 3 and parent_id and not tier3_reason:
        parent = nodes[parent_id]
        if parent.get("tier") == 3:
            return (
                None,
                "BLOCKED: Consecutive Tier-3 add-on trick wave under '{}'. "
                "For native LR/WD/temperature calibration of a Tier-1 mechanism, attach --calibration-bracket "
                "on the Tier-1 node instead; or provide --tier3-reason if fixing baseline fairness.".format(parent_id),
                warnings,
            )

    if stage == "B":
        support_ref = supporting_stage_a_node or parent_id or ""
        passed, report = check_stage_b_gate(
            bridge, spec, tree, support_ref, allow_baseline=is_baseline
        )
        if not passed:
            return None, json.dumps(report, indent=2, ensure_ascii=False), warnings

    inherited_revisit = 0
    if parent_id and parent_id in nodes:
        pnode = nodes[parent_id]
        if pnode.get("status") == "revisiting" or int(pnode.get("revisit_count", 0)) >= 1:
            inherited_revisit = max(1, int(pnode.get("revisit_count", 0)))
            if pnode.get("status") == "revisiting":
                pnode["status"] = "revisited_expanded"
                pnode["updated_at"] = now_iso()

    if isinstance(coupled_raw, list):
        coupled = [str(x).strip() for x in coupled_raw if str(x).strip()]
    else:
        coupled = [x.strip() for x in str(coupled_raw or "").split(",") if x.strip()]

    node = {
        "node_id": node_id,
        "parent_id": parent_id,
        "title": str(getattr(item, "title", "") or ""),
        "tier": tier,
        "stage": stage,
        "is_baseline": is_baseline,
        "supporting_stage_a_node": supporting_stage_a_node,
        "status": "pending",
        "hypothesis": str(getattr(item, "hypothesis", "") or ""),
        "bottleneck": str(getattr(item, "bottleneck", "") or ""),
        "expected_signature": str(getattr(item, "expected_signature", "") or ""),
        "falsification": str(getattr(item, "falsification", "") or ""),
        "coupled_components": coupled,
        "calibration_bracket": calib,
        "tier3_reason": tier3_reason,
        "inspiration_card": str(getattr(item, "inspiration_card", "") or ""),
        "branch": str(getattr(item, "branch", "") or ""),
        "commit": str(getattr(item, "commit", "") or ""),
        "run_ids": [],
        "run_history": [],
        "metrics": {},
        "diagnostics": {},
        "slice_metrics": {},
        "slice_evidence": "",
        "scaling_evidence": "",
        "serendipity_flag": False,
        "serendipity_note": "",
        "fidelity_verified": False,
        "park_reason": "",
        "reopen_trigger": "",
        "park_priority": 0.0,
        "revisit_count": inherited_revisit,
        "critic_verdict": "",
        "approve_stage_b": False,
        "strikes": 0,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "registered_wave": int(rt_wave or 0) + 1,
    }
    if spec.get("research_mode") == "aggressive" and stage == "A":
        parent = nodes.get(parent_id, {})
        track = exploration_track
        root = parent.get("incubation_root")
        if parent.get("critic_verdict") == "INCUBATE" or root or track == "incubation":
            root = root or parent_id
            if not root or nodes.get(root, {}).get("is_baseline"):
                return None, "Incubation requires a candidate parent", warnings
            used = sum(n.get("incubation_root") == root for n in nodes.values())
            inc_limit = int(policy.resolve_scheduling_config(spec).get("incubation_trials", 3))
            if used >= inc_limit:
                return None, "Incubation budget exhausted for " + root, warnings
            node["incubation_root"] = root
            track = "incubation"
        node.update(research_mode="aggressive", exploration_track=track, method_family=method_family)
    node["method_family"] = method_family
    try:
        if isinstance(config_json, dict):
            cfg = config_json
        else:
            cfg = json.loads(config_json or "{}")
        if not isinstance(cfg, dict):
            raise ValueError("expected an experiment configuration object")
        if plan_id:
            state = bridge.read_json(paths["root"] + "/planning/state.json", default={})
            if state.get("contract") != planner.contract_key(spec):
                raise ValueError("stale plan contract")
            current = planner.queue_view(state.get("queue", []), tree, spec, state.get("cap", 0))
            q = next((x for x in current if x["id"] == plan_id and x["state"] == "candidate"), None)
            if (
                not q or q["stage"] != "A" or node["stage"] != "A"
                or (q.get("parent") or "") != (node["parent_id"] or "")
                or q["family"] != node["method_family"] or (bool(cfg) and cfg != q["config"])
                or (spec.get("research_mode") == "aggressive" and q["track"] != node.get("exploration_track"))
            ):
                raise ValueError("mismatched plan card")
            if any(x.get("plan_id") == plan_id for x in nodes.values()):
                raise ValueError("plan already registered")
            node["plan_id"] = plan_id
            cfg = q["config"]
        node["experiment_config"] = cfg
        node["fingerprint"] = planner.node_key(node)
    except (TypeError, ValueError) as exc:
        return None, "Invalid plan or config: " + str(exc), warnings
    same = [k for k, n in nodes.items() if planner.node_key(n) == node["fingerprint"]]
    if same and not repeat_reason:
        if cfg:
            return None, "Duplicate settings for {}. For a replication give --repeat-reason".format(same), warnings
        warnings.append("Possible repeat {}. Compare settings with prior trials.".format(same))
    node["repeat_reason"] = repeat_reason
    nodes[node_id] = node
    return (
        {
            "added": node_id,
            "stage": stage,
            "tier": tier,
            "coupled_components": coupled,
            "calibration_bracket": calib,
        },
        None,
        warnings,
    )


def _read_batch_payload(file_arg: str, wrapper_key: str) -> List[Dict[str, Any]]:
    if file_arg == "-":
        raw = sys.stdin.read()
    else:
        with open(file_arg, "r", encoding="utf-8") as fh:
            raw = fh.read()
    data = json.loads(raw)
    if isinstance(data, dict) and wrapper_key in data:
        data = data[wrapper_key]
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a non-empty JSON array (or object with '{}' list).".format(wrapper_key))
    return data


def cmd_add_node(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    rt_for_wave = bridge.read_json(paths["runtime"], default={})
    result, err, warns = _apply_add_node_item(
        bridge, paths, spec, tree, int(rt_for_wave.get("wave", 0) or 0), args
    )
    for w in warns:
        print(w, file=sys.stderr)
    if err is not None:
        print(err, file=sys.stderr)
        return 2
    tree["updated_at"] = now_iso()
    bridge.write_json_atomic(paths["tree"], tree)
    render_all_docs(bridge, spec, tree)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_add_nodes_batch(args: argparse.Namespace) -> int:
    """Two-phase atomic batch node registration (all-or-nothing in-memory validation before single write)."""
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    try:
        items = _read_batch_payload(args.file, "nodes")
    except Exception as exc:
        print("ERROR reading batch nodes JSON: {}".format(exc), file=sys.stderr)
        return 2
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    rt_for_wave = bridge.read_json(paths["runtime"], default={})
    rt_wave = int(rt_for_wave.get("wave", 0) or 0)
    tree_copy = copy.deepcopy(tree)
    results = []  # type: List[Dict[str, Any]]
    errors = []  # type: List[str]
    all_warns = []  # type: List[str]
    for idx, raw_item in enumerate(items):
        if not isinstance(raw_item, dict):
            errors.append("[item {}] expected JSON object.".format(idx))
            continue
        ns = argparse.Namespace(
            node_id=raw_item.get("node_id", ""),
            parent_id=raw_item.get("parent_id", "baseline_stage_a"),
            title=raw_item.get("title", ""),
            tier=raw_item.get("tier", 1),
            stage=raw_item.get("stage", "A"),
            is_baseline=bool(raw_item.get("is_baseline", False)),
            supporting_stage_a_node=raw_item.get("supporting_stage_a_node", ""),
            hypothesis=raw_item.get("hypothesis", ""),
            bottleneck=raw_item.get("bottleneck", ""),
            expected_signature=raw_item.get("expected_signature", ""),
            falsification=raw_item.get("falsification", ""),
            coupled_components=raw_item.get("coupled_components", ""),
            calibration_bracket=raw_item.get("calibration_bracket", ""),
            tier3_reason=raw_item.get("tier3_reason", ""),
            inspiration_card=raw_item.get("inspiration_card", ""),
            branch=raw_item.get("branch", ""),
            commit=raw_item.get("commit", ""),
            method_family=raw_item.get("method_family", ""),
            exploration_track=raw_item.get("exploration_track", "new_mechanism"),
            config_json=raw_item.get("config_json", raw_item.get("config", "")),
            plan_id=raw_item.get("plan_id", ""),
            repeat_reason=raw_item.get("repeat_reason", ""),
        )
        res, err, warns = _apply_add_node_item(bridge, paths, spec, tree_copy, rt_wave, ns)
        all_warns.extend(warns)
        if err is not None:
            errors.append("[item {} {}] {}".format(idx, ns.node_id or "?", err))
        elif res is not None:
            results.append(res)
    if errors:
        print(
            "BLOCKED (add-nodes-batch rolled back, 0 bytes written):\n" + "\n".join(errors),
            file=sys.stderr,
        )
        return 2
    for w in all_warns:
        print(w, file=sys.stderr)
    tree_copy["updated_at"] = now_iso()
    bridge.write_json_atomic(paths["tree"], tree_copy)
    render_all_docs(bridge, spec, tree_copy)
    print(json.dumps({"added_count": len(results), "nodes": results}, indent=2, ensure_ascii=False))
    return 0


def apply_result_to_tree(
    bridge: NASBridge,
    paths: Dict[str, str],
    spec: Dict[str, Any],
    tree: Dict[str, Any],
    node_id: str,
    status: str,
    metrics: Dict[str, Any],
    diagnostics: Optional[Dict[str, Any]] = None,
    slice_metrics_override: Optional[Dict[str, Any]] = None,
    run_id: str = "",
    commit: str = "",
    slice_evidence: str = "",
    scaling_evidence: str = "",
    serendipity_note: str = "",
    fidelity_verified: bool = False,
    note: str = "",
    render_docs: bool = True,
) -> Dict[str, Any]:
    """Deterministically record one completed/crashed run result into NAS tree.json & ledger.tsv (0 LLM tokens)."""
    nodes = tree.get("nodes", {})
    if node_id not in nodes:
        raise KeyError("node_id '{}' not found.".format(node_id))

    node = nodes[node_id]
    diagnostics = diagnostics or {}
    slice_metrics = {}  # type: Dict[str, Any]
    if isinstance(diagnostics.get("slice_metrics"), dict):
        slice_metrics.update(diagnostics["slice_metrics"])
    if slice_metrics_override:
        slice_metrics.update(slice_metrics_override)

    node["metrics"] = metrics
    node["diagnostics"] = diagnostics
    if slice_metrics:
        node["slice_metrics"] = slice_metrics
    node["status"] = status
    if run_id and run_id not in node["run_ids"]:
        node["run_ids"].append(run_id)
    if commit:
        node["commit"] = commit
    eff_slice_ev = slice_evidence or str(diagnostics.get("slice_evidence") or "").strip()
    eff_scaling_ev = scaling_evidence or str(diagnostics.get("scaling_evidence") or "").strip()
    if eff_slice_ev:
        node["slice_evidence"] = eff_slice_ev
    if eff_scaling_ev:
        node["scaling_evidence"] = eff_scaling_ev
    if fidelity_verified:
        node["fidelity_verified"] = True
    node["updated_at"] = now_iso()

    primary_key = spec.get("primary_metric", "primary_metric")
    direction = spec.get("direction", "maximize")
    val = metrics.get(primary_key)
    if val is None and "primary_metric" in metrics:
        val = metrics["primary_metric"]

    base_val = (
        find_stage_a_baseline(tree, primary_key)
        if node.get("stage") == "A"
        else find_stage_b_baseline(tree, primary_key)
    )
    delta = None  # type: Optional[float]
    if isinstance(val, (int, float)) and base_val is not None and not node.get("is_baseline"):
        delta = metric_delta(float(val), float(base_val), direction)

    unconverged, grok_reasons = detect_grokking_or_unconverged(metrics, diagnostics)
    node["unconverged_or_grokking_flag"] = unconverged
    node["unconverged_reasons"] = grok_reasons

    ser_flag, ser_note = detect_serendipity(diagnostics, serendipity_note or "")
    if ser_flag:
        node["serendipity_flag"] = True
        node["serendipity_note"] = ser_note

    # Preserve full longitudinal run_history (crucial for EXTEND epoch trajectories & scaling probes)
    node.setdefault("run_history", []).append(
        {
            "timestamp": now_iso(),
            "run_id": run_id or "",
            "status": status,
            "epochs_completed": metrics.get("epochs_completed"),
            "best_epoch": metrics.get("best_epoch"),
            "primary_metric": val,
            "delta_vs_baseline": None if delta is None else round(delta, 6),
            "unconverged_or_grokking_flag": unconverged,
            "serendipity_flag": ser_flag,
            "slice_metrics": slice_metrics,
            "note": note or "",
        }
    )

    # Update strike counter ONLY for converged, non-serendipitous, non-scaling-positive completed runs
    parent_id = node.get("parent_id")
    if (
        status == "completed"
        and not node.get("is_baseline")
        and not unconverged
        and not ser_flag
        and delta is not None
    ):
        min_gain = float(spec.get("stage_a_min_gain", 0.0))
        improved = (
            delta >= min_gain
            or bool(node.get("slice_evidence"))
            or bool(node.get("scaling_evidence"))
        )
        parent_strikes = (
            int(nodes[parent_id].get("strikes", 0))
            if parent_id and parent_id in nodes
            else 0
        )
        prev_self_strikes = int(node.get("strikes", 0))
        node["strikes"] = 0 if improved else (max(parent_strikes, prev_self_strikes) + 1)

    tree["updated_at"] = now_iso()
    bridge.write_json_atomic(paths["tree"], tree)

    flags = []  # type: List[str]
    if unconverged:
        flags.append("GROK/UNCONV")
    if ser_flag:
        flags.append("SERENDIPITY")
    if node.get("scaling_evidence"):
        flags.append("SCALING_SLOPE")

    row = "{ts}\t{nid}\t{pid}\tT{tier}\t{stage}\t{status}\t{rid}\t{ep}\t{val}\t{delta}\t{flags}\t{verdict}\t{note}\n".format(
        ts=now_iso(),
        nid=node_id,
        pid=node.get("parent_id") or "-",
        tier=node.get("tier", 1),
        stage=node.get("stage", "A"),
        status=status,
        rid=run_id or "-",
        ep=metrics.get("epochs_completed", "-"),
        val="" if val is None else "{:.5f}".format(float(val)),
        delta="" if delta is None else "{:+.5f}".format(delta),
        flags=",".join(flags) or "-",
        verdict=node.get("critic_verdict") or "-",
        note=(note or "").replace("\t", " ").replace("\n", " "),
    )
    bridge.append_text(paths["ledger"], row)
    if render_docs:
        render_all_docs(bridge, spec, tree)

    return {
        "node_id": node_id,
        "status": status,
        "primary_metric": val,
        "delta_vs_baseline": None if delta is None else round(delta, 6),
        "run_history_len": len(node.get("run_history", [])),
        "strikes": node.get("strikes", 0),
        "unconverged_or_grokking_flag": unconverged,
        "unconverged_reasons": grok_reasons,
        "serendipity_flag": ser_flag,
        "serendipity_note": ser_note,
    }


def auto_record_baseline_review(
    bridge: NASBridge,
    paths: Dict[str, str],
    spec: Dict[str, Any],
    tree: Dict[str, Any],
    wave: int,
    node_id: str,
) -> Dict[str, Any]:
    """Zero-token deterministic review for baseline-only waves (skips unnecessary Max/XHigh Critic)."""
    node = tree.get("nodes", {}).get(node_id)
    if not node or not node.get("is_baseline"):
        raise ValueError("Node '{}' is not a baseline node.".format(node_id))
    primary_key = spec.get("primary_metric", "primary_metric")
    val = (node.get("metrics") or {}).get(primary_key, (node.get("metrics") or {}).get("primary_metric"))
    node["status"] = "keep"
    node["critic_verdict"] = "PIVOT"
    node["updated_at"] = now_iso()
    review = {
        "wave": int(wave),
        "timestamp": now_iso(),
        "node_id": node_id,
        "verdict": "PIVOT",
        "approve_stage_b": False,
        "fidelity_verified": True,
        "scores": {},
        "rationale": "Zero-token auto-ingest: Stage-{} baseline established ({}={}). Skipping heavyweight Critic turn.".format(
            node.get("stage", "A"), primary_key, val
        ),
        "directive": "[NEW_IDEA] Baseline established. Seed 1-2 orthogonal Tier-1 Stage-A hypotheses targeting the core bottleneck.",
        "auto_fast_track": True,
    }
    tree.setdefault("reviews", []).append(review)
    tree["updated_at"] = now_iso()
    bridge.write_json_atomic(paths["tree"], tree)
    render_all_docs(bridge, spec, tree)
    return review


def cmd_record_result(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    nodes = tree.get("nodes", {})

    if args.node_id not in nodes:
        print("ERROR: node_id '{}' not found.".format(args.node_id), file=sys.stderr)
        return 2

    metrics = json.loads(args.metrics_json) if args.metrics_json else {}
    diagnostics = json.loads(args.diagnostics_json) if args.diagnostics_json else {}

    if args.metrics_file:
        metrics = bridge.read_json(args.metrics_file)
    if args.diagnostics_file and bridge.isfile(args.diagnostics_file):
        diagnostics = bridge.read_json(args.diagnostics_file)

    slice_override = json.loads(args.slice_metrics_json) if args.slice_metrics_json else None
    out = apply_result_to_tree(
        bridge=bridge,
        paths=paths,
        spec=spec,
        tree=tree,
        node_id=args.node_id,
        status=args.status,
        metrics=metrics,
        diagnostics=diagnostics,
        slice_metrics_override=slice_override,
        run_id=args.run_id or "",
        commit=args.commit or "",
        slice_evidence=args.slice_evidence or "",
        scaling_evidence=args.scaling_evidence or "",
        serendipity_note=args.serendipity_note or "",
        fidelity_verified=bool(args.fidelity_verified),
        note=args.note or "",
        render_docs=True,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def _apply_review_item(
    bridge: NASBridge,
    paths: Dict[str, str],
    spec: Dict[str, Any],
    tree: Dict[str, Any],
    sched_cfg: Dict[str, Any],
    item: Any,
    defer_eviction: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate and apply one Critic verdict into an in-memory tree without writing any files yet."""
    nodes = tree.get("nodes", {})
    node_id = str(getattr(item, "node_id", "") or "").strip()
    verdict = str(getattr(item, "verdict", "") or "").upper()
    pivot_scope = verdict if verdict in planner.PIVOTS else ""
    approve_stage_b = bool(getattr(item, "approve_stage_b", False))
    if pivot_scope:
        if approve_stage_b:
            return None, "Pivot cannot approve Stage B"
        verdict = "PIVOT"
    if verdict in policy.NEW_VERDICTS:
        candidate = nodes.get(node_id, {})
        if (
            spec.get("research_mode") != "aggressive"
            or approve_stage_b
            or candidate.get("stage") != "A"
            or candidate.get("is_baseline")
            or candidate.get("status") not in ("completed", "keep", "milestone", "revisiting")
            or not (candidate.get("fidelity_verified") or bool(getattr(item, "fidelity_verified", False)))
        ):
            return None, "Blocked exploratory verdict: requires aggressive mode, verified Stage A, no B approval"
    if verdict not in VALID_VERDICTS:
        return None, "ERROR: Invalid verdict '{}'. Must be one of {}.".format(verdict, VALID_VERDICTS)
    if node_id not in nodes:
        return None, "ERROR: node_id '{}' not found.".format(node_id)

    node = nodes[node_id]
    fidelity_ok = bool(getattr(item, "fidelity_verified", False) or node.get("fidelity_verified"))
    if (
        verdict == "KILL"
        and int(node.get("tier", 1)) == 1
        and not node.get("is_baseline")
        and not fidelity_ok
    ):
        return (
            None,
            "BLOCKED (Pre-Kill Fidelity Gate): Cannot KILL Tier-1 node '{}' without verifying "
            "implementation fidelity (non-zero target gradients, loss scale sanity, toy sanity check, "
            "and full convergence). Issue --verdict DIAGNOSE first, OR pass --fidelity-verified "
            "once bug-free execution has been confirmed.".format(node_id),
        )

    raw_scores = getattr(item, "scores_json", "{}")
    if isinstance(raw_scores, dict):
        scores = raw_scores
    else:
        scores = json.loads(raw_scores or "{}")
    wave_num = int(getattr(item, "wave", 0))
    pareto_override_reason = str(getattr(item, "pareto_override_reason", "") or "").strip()
    rationale = str(getattr(item, "rationale", "") or "")
    directive = str(getattr(item, "directive", "") or "")

    if verdict == "KILL" and sched_cfg.get("pareto_protection", True) and not pareto_override_reason:
        pp = evaluate_pareto_protection(spec, tree, node)
        if pp["protected"]:
            sched_now = policy.analyze_scheduling_state(tree, spec, wave_num, max_gpus=1, sched_cfg=sched_cfg)
            is_agg = spec.get("research_mode") == "aggressive"
            if not is_agg:
                suggested = "DIAGNOSE or PARK (conservative mode)"
            elif sched_now["focus_full"]:
                suggested = "PARK (WIP {}/{} full -> queue in Reserve Pool)".format(
                    sched_now["active_focus_count"], sched_now["max_active_focus"]
                )
            else:
                suggested = "INCUBATE (WIP {}/{} open -> grant exploration chance)".format(
                    sched_now["active_focus_count"], sched_now["max_active_focus"]
                )
            return (
                None,
                "BLOCKED (Pareto Protection Gate): Node '{}' shows clear gains ({}) without catastrophic collapse. "
                "Do NOT permanently KILL it; prefer {} or DIAGNOSE, OR pass --pareto-override-reason if decisive "
                "refutation proves the gains are spurious/leaked.".format(
                    node_id, ", ".join(pp["reasons"][:4]), suggested
                ),
            )

    if verdict in ("INCUBATE", "DEEPEN") and not bool(getattr(item, "allow_wip_overflow", False)):
        sched_now = policy.analyze_scheduling_state(tree, spec, wave_num, max_gpus=1, sched_cfg=sched_cfg)
        lineage_root = node.get("incubation_root") or node_id
        existing_roots = {x["root"] for x in sched_now["active_focus_lineages"]}
        is_stage_b_graduation = (
            verdict == "DEEPEN"
            and approve_stage_b
            and (
                node_id in set(sched_now.get("graduation_ready_ids") or [])
                or int(sched_now.get("stage_b_slots_remaining", 0) or 0) > 0
            )
        )
        if not is_stage_b_graduation and lineage_root not in existing_roots and sched_now["focus_full"]:
            active_desc = ", ".join(
                "{}({} wait={}w)".format(x["root"], x["verdict"], x["wait_waves"])
                for x in sched_now["active_focus_lineages"]
            )
            return (
                None,
                "BLOCKED (Active Focus WIP Cap M={}): Already running {}/{} active focus lineages [{}]. "
                "Finish/close/PARK a weaker lineage first, OR PARK '{}' in the Reserve Pool to wait for an open slot "
                "(pass --allow-wip-overflow ONLY for explicit human override).".format(
                    sched_now["max_active_focus"],
                    sched_now["active_focus_count"],
                    sched_now["max_active_focus"],
                    active_desc,
                    node_id,
                ),
            )

    max_revisits = int(sched_cfg.get("max_auto_revisits", 1) or 1)
    if verdict == "PARK" and int(node.get("revisit_count", 0)) >= max_revisits:
        return (
            None,
            "BLOCKED (Reserve Pool Anti-Loop): Node '{}' was already revisited from the Reserve Pool "
            "(revisit_count={}/{}). Issue a decisive verdict (DEEPEN or KILL) instead of re-parking!".format(
                node_id, node.get("revisit_count", 0), max_revisits
            ),
        )

    node["critic_verdict"] = verdict
    node["pivot_scope"] = pivot_scope
    node["critic_scores"] = scores
    node["critic_rationale"] = rationale
    node["critic_directive"] = directive
    node["approve_stage_b"] = bool(approve_stage_b and verdict == "DEEPEN")
    if verdict in ("INCUBATE", "DEEPEN"):
        node["approved_wave"] = wave_num
    reject_grad_reason = str(getattr(item, "reject_graduation_reason", "") or "").strip()
    if reject_grad_reason:
        node["graduation_rejected_reason"] = reject_grad_reason
    if pareto_override_reason:
        node["pareto_override_reason"] = pareto_override_reason
    if fidelity_ok:
        node["fidelity_verified"] = True
    if str(getattr(item, "slice_evidence", "") or ""):
        node["slice_evidence"] = str(getattr(item, "slice_evidence")).strip()
    if str(getattr(item, "scaling_evidence", "") or ""):
        node["scaling_evidence"] = str(getattr(item, "scaling_evidence")).strip()
    if str(getattr(item, "serendipity_note", "") or ""):
        node["serendipity_flag"] = True
        node["serendipity_note"] = str(getattr(item, "serendipity_note")).strip()
        node["strikes"] = 0
    if verdict in ("DEEPEN", "REFRAME"):
        node["strikes"] = 0

    evicted_from_pool = []  # type: List[str]
    park_cap = int(
        getattr(item, "reserve_capacity", None)
        if getattr(item, "reserve_capacity", None) is not None
        else sched_cfg.get("reserve_capacity", DEFAULT_RESERVE_CAPACITY)
    )
    if verdict == "KILL":
        node["status"] = "pruned"
    elif verdict == "PIVOT":
        node["status"] = "pivoted"
    elif verdict == "PARK":
        node["status"] = "parked"
        node["park_reason"] = (str(getattr(item, "park_reason", "") or "positive_mean_trend")).strip()
        node["reopen_trigger"] = (
            str(getattr(item, "reopen_trigger", "") or "Re-evaluate when active frontier is exhausted or stronger evidence arrives.")
        ).strip()
        pp_val = getattr(item, "park_priority", None)
        if pp_val is not None:
            node["park_priority"] = float(pp_val)
        elif scores:
            vals = [float(v) for v in scores.values() if isinstance(v, (int, float))]
            node["park_priority"] = round(sum(vals) / len(vals), 2) if vals else 3.0
        else:
            node["park_priority"] = 3.0
    elif verdict == "REFRAME":
        node["status"] = "reframe_alert"
    elif verdict == "DEEPEN":
        node.pop("graduation_rejected_reason", None)
        if bool(getattr(item, "mark_milestone", False)):
            node["status"] = "milestone"
        elif node.get("status") in ("parked", "revisiting", "evicted_from_reserve") and node.get("metrics"):
            node["status"] = "completed"
    node["updated_at"] = now_iso()

    if verdict == "PARK" and not defer_eviction:
        evicted_from_pool = enforce_reserve_capacity(tree, capacity=park_cap, spec=spec)

    review_rel = "wave-{:03d}-{}-critic.md".format(wave_num, node_id)
    review_path = posixpath.join(paths["reviews"], review_rel)
    if bridge.isfile(review_path):
        review_rel = review_rel[:-3] + "-" + uuid.uuid4().hex[:12] + ".md"
        review_path = posixpath.join(paths["reviews"], review_rel)
    override_line = (
        "- **Pareto Override Reason**: {}\n".format(pareto_override_reason)
        if pareto_override_reason
        else ""
    )
    review_md = (
        "# Wave {:03d} Independent Critic Review: `{}`\n\n"
        "- **Timestamp**: {}\n"
        "- **Node**: `{}` ({}, Tier-{}, Stage-{})\n"
        "- **Verdict**: **{}**\n"
        "- **Approve Stage-B**: `{}` | **Fidelity Verified**: `{}`\n"
        "- **Scores**: `{}`\n"
        "{}\n"
        "## Rationale\n\n{}\n\n"
        "## Mandatory Directive for Next Wave\n\n{}\n"
    ).format(
        wave_num,
        node_id,
        now_iso(),
        node_id,
        node.get("title", ""),
        node.get("tier", 1),
        node.get("stage", "A"),
        pivot_scope or verdict,
        node["approve_stage_b"],
        node.get("fidelity_verified", False),
        json.dumps(scores, ensure_ascii=False),
        override_line,
        rationale,
        directive,
    )
    review_entry = {
        "timestamp": now_iso(),
        "wave": wave_num,
        "research_mode": spec.get("research_mode", "conservative"),
        "node_id": node_id,
        "verdict": verdict,
        "pivot_scope": pivot_scope,
        "approve_stage_b": node["approve_stage_b"],
        "fidelity_verified": node.get("fidelity_verified", False),
        "scores": scores,
        "rationale": rationale,
        "directive": directive,
        "file": review_rel,
    }
    if pareto_override_reason:
        review_entry["pareto_override_reason"] = pareto_override_reason
    if reject_grad_reason:
        review_entry["graduation_rejected_reason"] = reject_grad_reason
    tree.setdefault("reviews", []).append(review_entry)
    return (
        {
            "recorded_review": review_path,
            "review_md": review_md,
            "node_id": node_id,
            "verdict": verdict,
            "approve_stage_b": node["approve_stage_b"],
            "fidelity_verified": node.get("fidelity_verified", False),
            "evicted_from_reserve": evicted_from_pool,
            "park_cap": park_cap,
            "rationale": rationale,
        },
        None,
    )


def cmd_record_review(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    sched_cfg = policy.resolve_scheduling_config(spec)
    res, err = _apply_review_item(bridge, paths, spec, tree, sched_cfg, args, defer_eviction=False)
    if err is not None or res is None:
        print(err or "ERROR: review rejected.", file=sys.stderr)
        return 2
    bridge.write_text_atomic(res["recorded_review"], res["review_md"])
    tree["updated_at"] = now_iso()
    bridge.write_json_atomic(paths["tree"], tree)
    if res["verdict"] == "REFRAME":
        rt = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
        rt["phase"] = "REFRAME_ALERT"
        rt["reframe_node_id"] = res["node_id"]
        rt["reframe_rationale"] = res["rationale"]
        rt["updated_at"] = now_iso()
        bridge.write_json_atomic(paths["runtime"], rt)
    render_all_docs(bridge, spec, tree)
    print(
        json.dumps(
            {
                "recorded_review": res["recorded_review"],
                "node_id": res["node_id"],
                "verdict": res["verdict"],
                "approve_stage_b": res["approve_stage_b"],
                "fidelity_verified": res["fidelity_verified"],
                "evicted_from_reserve": res["evicted_from_reserve"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_record_review_batch(args: argparse.Namespace) -> int:
    """Two-phase atomic batch Critic review recording (zero stray files on error; deferred reserve eviction)."""
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    try:
        items = _read_batch_payload(args.file, "reviews")
    except Exception as exc:
        print("ERROR reading batch reviews JSON: {}".format(exc), file=sys.stderr)
        return 2
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    sched_cfg = policy.resolve_scheduling_config(spec)
    tree_copy = copy.deepcopy(tree)
    pending = []  # type: List[Dict[str, Any]]
    errors = []  # type: List[str]
    used_paths = set()
    any_park = False
    park_cap = int(sched_cfg.get("reserve_capacity", DEFAULT_RESERVE_CAPACITY))
    for idx, raw_item in enumerate(items):
        if not isinstance(raw_item, dict):
            errors.append("[item {}] expected JSON object.".format(idx))
            continue
        ns = argparse.Namespace(
            wave=raw_item.get("wave", getattr(args, "wave", None)),
            node_id=raw_item.get("node_id", ""),
            verdict=raw_item.get("verdict", ""),
            approve_stage_b=bool(raw_item.get("approve_stage_b", False)),
            mark_milestone=bool(raw_item.get("mark_milestone", False)),
            fidelity_verified=bool(raw_item.get("fidelity_verified", False)),
            slice_evidence=raw_item.get("slice_evidence", ""),
            scaling_evidence=raw_item.get("scaling_evidence", ""),
            serendipity_note=raw_item.get("serendipity_note", ""),
            park_reason=raw_item.get("park_reason", ""),
            reopen_trigger=raw_item.get("reopen_trigger", ""),
            park_priority=raw_item.get("park_priority", None),
            reserve_capacity=raw_item.get("reserve_capacity", None),
            pareto_override_reason=raw_item.get("pareto_override_reason", ""),
            reject_graduation_reason=raw_item.get("reject_graduation_reason", ""),
            allow_wip_overflow=bool(raw_item.get("allow_wip_overflow", False)),
            scores_json=raw_item.get("scores_json", raw_item.get("scores", {})),
            rationale=raw_item.get("rationale", ""),
            directive=raw_item.get("directive", ""),
        )
        if ns.wave is None:
            errors.append("[item {} {}] missing 'wave'.".format(idx, ns.node_id or "?"))
            continue
        res, err = _apply_review_item(bridge, paths, spec, tree_copy, sched_cfg, ns, defer_eviction=True)
        if err is not None or res is None:
            errors.append("[item {} {}] {}".format(idx, ns.node_id or "?", err or "rejected"))
            continue
        # Ensure unique review filename if same node appears twice in one batch
        if res["recorded_review"] in used_paths:
            base_p = res["recorded_review"][:-3]
            new_p = base_p + "-" + uuid.uuid4().hex[:12] + ".md"
            res["recorded_review"] = new_p
            tree_copy["reviews"][-1]["file"] = posixpath.basename(new_p)
        used_paths.add(res["recorded_review"])
        if res["verdict"] == "PARK":
            any_park = True
            park_cap = int(res["park_cap"])
        pending.append(res)
    if errors:
        print(
            "BLOCKED (record-review-batch rolled back, 0 files written):\n" + "\n".join(errors),
            file=sys.stderr,
        )
        return 2
    evicted = enforce_reserve_capacity(tree_copy, capacity=park_cap, spec=spec) if any_park else []
    for res in pending:
        bridge.write_text_atomic(res["recorded_review"], res["review_md"])
    tree_copy["updated_at"] = now_iso()
    bridge.write_json_atomic(paths["tree"], tree_copy)
    reframes = [r for r in pending if r["verdict"] == "REFRAME"]
    if reframes:
        rf = reframes[0]
        rt = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
        rt["phase"] = "REFRAME_ALERT"
        rt["reframe_node_id"] = rf["node_id"]
        rt["reframe_rationale"] = rf["rationale"]
        rt["updated_at"] = now_iso()
        bridge.write_json_atomic(paths["runtime"], rt)
    render_all_docs(bridge, spec, tree_copy)
    print(
        json.dumps(
            {
                "recorded_count": len(pending),
                "reviews": [
                    {
                        "recorded_review": r["recorded_review"],
                        "node_id": r["node_id"],
                        "verdict": r["verdict"],
                        "approve_stage_b": r["approve_stage_b"],
                        "fidelity_verified": r["fidelity_verified"],
                    }
                    for r in pending
                ],
                "evicted_from_reserve": evicted,
                "reframe_triggered": bool(reframes),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_reopen_node(args: argparse.Namespace) -> int:
    """Pull a parked candidate out of the Reserve Pool for a single decisive re-evaluation."""
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    nodes = tree.get("nodes", {})

    if args.node_id not in nodes:
        print("ERROR: node_id '{}' not found.".format(args.node_id), file=sys.stderr)
        return 2
    node = nodes[args.node_id]
    if node.get("status") != "parked":
        print(
            "ERROR: node '{}' has status '{}' (only 'parked' nodes can be reopened from Reserve Pool).".format(
                args.node_id, node.get("status")
            ),
            file=sys.stderr,
        )
        return 2
    max_revisits = int(policy.resolve_scheduling_config(spec).get("max_auto_revisits", 1) or 1)
    if int(node.get("revisit_count", 0)) >= max_revisits:
        print(
            "BLOCKED: node '{}' already reached max revisit_count ({}).".format(
                args.node_id, max_revisits
            ),
            file=sys.stderr,
        )
        return 2

    active_frontier = get_active_frontier_nodes(tree)
    if active_frontier and not args.force_with_active_frontier:
        print(
            "BLOCKED (Active-Frontier-First Rule): Active frontier still has live work ({}). "
            "Finish/exhaust active directions first, OR pass --force-with-active-frontier ONLY if new evidence "
            "directly matched reopen_trigger ('{}').".format(
                active_frontier, node.get("reopen_trigger", "")
            ),
            file=sys.stderr,
        )
        return 2

    node["status"] = "revisiting"
    node["revisit_count"] = int(node.get("revisit_count", 0)) + 1
    node["reopen_rationale"] = args.rationale
    node["critic_verdict"] = "DIAGNOSE"
    node["updated_at"] = now_iso()
    tree["updated_at"] = now_iso()
    bridge.write_json_atomic(paths["tree"], tree)
    render_all_docs(bridge, spec, tree)
    print(
        json.dumps(
            {
                "reopened": args.node_id,
                "status": "revisiting",
                "revisit_count": node["revisit_count"],
                "reopen_trigger": node.get("reopen_trigger", ""),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_switch_mode(args):
    """Only the charter and spec change. Keep an immutable recovery copy of both."""
    br = NASBridge(args.project_dir, server=args.server, config_path=args.config, force_local=args.local)
    paths = ar_paths(br)
    rt = br.read_json(paths["runtime"])
    spec = br.read_json(paths["spec"])
    if (rt.get("wave") != args.after_wave or rt.get("phase") not in ("WAITING", "IDLE", "INIT", "READY", "FINISHED")
            or rt.get("active_run_ids") or rt.get("active_run_id")):
        print("Pause at a completed wave boundary without live runs before switching", file=sys.stderr)
        return 2
    old = br.read_text(paths["mission"])
    with open(args.mission_file, encoding="utf-8") as f:
        charter = f.read()
    _, meta, _, errors = parse_mission_frontmatter(charter)
    if errors or meta.get("research_mode") != args.research_mode or policy.mode_issues(meta):
        print("Confirm the selected mode and validate the new charter", file=sys.stderr)
        return 2
    updated = dict(spec, **policy.contract(meta, spec, now_iso(), args.after_wave))
    updated["scheduling"] = {
        k: v
        for k, v in policy.resolve_scheduling_config(updated, meta=meta).items()
        if k != "explore_gpu_reserve_effective"
    }
    result = validate_mission_text(charter, bridge=br, spec=updated, strict=True)
    if (not result["ok"] or not verify_eval_locks(br, spec)[0] or
            meta.get("project_dir") != spec["project_dir"] or meta.get("repo_dir") != spec["repo_dir"]):
        print(format_mission_report(result), file=sys.stderr)
        return 2
    print(json.dumps(updated["mode_history"][-1], ensure_ascii=False))
    if args.dry_run:
        return 0
    if br.read_json(paths["runtime"]) != rt or br.read_json(paths["spec"]) != spec or br.read_text(paths["mission"]) != old:
        print("Concurrent update, aborting switch", file=sys.stderr)
        return 2
    folder = posixpath.join(paths["root"], "mode_history", uuid.uuid4().hex)
    br.mkdir_p(folder)
    br.write_text_atomic(posixpath.join(folder, "mission.md"), old)
    br.write_json_atomic(posixpath.join(folder, "spec.json"), spec)
    updated["mode_history"][-1]["backup"] = folder
    br.write_text_atomic(paths["mission"], charter)
    try:
        br.write_json_atomic(paths["spec"], updated)
    except Exception:
        br.write_text_atomic(paths["mission"], old)
        raise
    br.append_text(paths["journal"], "\n## [{}] Research mode {} after Wave {}. Prior contract {}\n".format(
        now_iso(), args.research_mode, args.after_wave, folder))
    return 0


def cmd_check_scope(args):
    br = NASBridge(args.project_dir, server=args.server, config_path=args.config, force_local=args.local)
    paths = ar_paths(br)
    spec, tree = (br.read_json(paths[k]) for k in ("spec", "tree"))
    node = tree["nodes"].get(args.node_id, {})
    domains = [v.strip() for v in args.domains.split(",") if v.strip()]
    ok, problems = verify_eval_locks(br, spec)
    issues = [] if ok else list(problems) or ["Evaluation locks failed"]
    _, meta, _, errors = parse_mission_frontmatter(br.read_text(paths["mission"]))
    issues += errors + policy.mode_issues(meta, spec)
    if args.command == "check-stage-e":
        issues += policy.screening_issues(spec, node, domains)
    else:
        if not domains or not set(domains).issubset(spec.get("confirmation_domains", [])):
            issues.append("No distinct user-authorized confirmation panel")
        if node.get("stage") != "B" or node.get("status") not in ("completed","keep","milestone") or not node.get("metrics"):
            issues.append("Require a completed Stage B candidate")
        elif not check_stage_b_gate(br, spec, tree, args.node_id)[0]:
            issues.append("Independent Stage B gate did not pass")
        approval = br.read_json(posixpath.join(paths["root"], "confirmation.json"), default={})
        if (approval.get("node_id") != args.node_id or approval.get("domains") != domains
                or approval.get("independent_approval") is not True or approval.get("selection_closed") is not True
                or approval.get("authorized_by_user") is not True or approval.get("status") != "frozen"
                or not approval.get("plan_sha256") or not br.isfile(posixpath.join(paths["root"], "confirmation_plan.json"))
                or br.sha256_file(posixpath.join(paths["root"], "confirmation_plan.json")) != approval["plan_sha256"]):
            issues.append("Missing unused, frozen, independently reviewed confirmation plan")
    print(json.dumps(dict(passed=not issues, node_id=args.node_id, domains=domains, reasons=issues), ensure_ascii=False))
    return 2 if issues else 0


def cmd_check_stage_b(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    passed, report = check_stage_b_gate(
        bridge, spec, tree, args.node_id, allow_baseline=bool(args.allow_baseline)
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if passed else 2


def focus_for_wave(tree, runtime, focus_ids, extra_ids=None):
    """Limit historical rows only. Baselines, live evidence, graduation candidates and guards stay visible."""
    nodes = tree.get("nodes", {})
    reviews = tree.get("reviews", [])
    wave = int(runtime.get("wave", 0))
    keep = set(focus_ids) | set(runtime.get("active_node_ids") or []) | set(extra_ids or ())
    keep.update(r.get("node_id") for r in reviews[-6:])
    keep.update(r.get("node_id") for r in reviews if int(r.get("wave") or 0) >= wave)
    keep.update(list(nodes)[-5:])
    for nid, n in nodes.items():
        panel = n.get("stage_e") or {}
        if (n.get("is_baseline") or n.get("approve_stage_b") or n.get("human_override")
                or n.get("serendipity_flag") or n.get("status") in ("pending", "revisiting")
                or (not n.get("critic_verdict") and n.get("status") in ("completed","keep","crash","discard","milestone"))
                or (panel and int(panel.get("wave") or 0) >= wave - 1)):
            keep.add(nid)
    keep.update(nodes[k].get("parent_id") for k in list(keep) if k in nodes)
    return keep.intersection(nodes)


def format_family_index(
    tree: Dict[str, Any],
    spec: Dict[str, Any],
    max_families: int = 15,
    priority_ids: Optional[set] = None,
) -> List[str]:
    """Render a capped L1 method-family index so 100+ node trees stay searchable without prompt bloat."""
    nodes = tree.get("nodes") or {}
    pk = spec.get("primary_metric", "primary_metric")
    direction = str(spec.get("direction") or "maximize").lower()
    prio = set(priority_ids or ())
    groups = {}  # type: Dict[str, List[Dict[str, Any]]]
    for nid, n in nodes.items():
        if n.get("is_baseline") or str(n.get("stage") or "A").upper() != "A":
            continue
        fam = str(n.get("method_family") or "").strip()
        if not fam:
            continue
        groups.setdefault(fam, []).append(n)
    if not groups:
        return []

    def _node_score(n: Dict[str, Any]) -> Tuple[float, float, float]:
        se = n.get("stage_e") if isinstance(n.get("stage_e"), dict) else {}
        g = se.get("gains") if isinstance(se.get("gains"), dict) else {}
        mb = float(g["macro_bacc"]) if _is_finite_number(g.get("macro_bacc")) else -1e9
        wd = float(g["worst_domain"]) if _is_finite_number(g.get("worst_domain")) else -1e9
        m = n.get("metrics") or {}
        pv = m.get(pk, m.get("primary_metric"))
        pr = float(pv) if _is_finite_number(pv) else -1e9
        if direction != "maximize" and pr > -1e8:
            pr = -pr
        return (mb, wd, pr)

    summaries = []
    for fam, items in groups.items():
        items_sorted = sorted(items, key=_node_score, reverse=True)
        best = items_sorted[0]
        is_prio = any(str(x.get("node_id") or "") in prio or x.get("serendipity_flag") for x in items)
        max_w = max(int(x.get("registered_wave") or 0) for x in items)
        se = best.get("stage_e") if isinstance(best.get("stage_e"), dict) else {}
        g = se.get("gains") if isinstance(se.get("gains"), dict) else {}
        if _is_finite_number(g.get("macro_bacc")):
            met_s = "E dBAcc={:+.2f}%".format(100.0 * float(g["macro_bacc"]))
            if _is_finite_number(g.get("macro_auroc")):
                met_s += " dAUC={:+.2f}%".format(100.0 * float(g["macro_auroc"]))
        else:
            m = best.get("metrics") or {}
            pv = m.get(pk, m.get("primary_metric"))
            met_s = "src={:.4f}".format(float(pv)) if _is_finite_number(pv) else "src=-"
        note = str(best.get("critic_rationale") or best.get("title") or "").replace("\n", " ").strip()
        note = re.sub(r"\s+", " ", note)[:52]
        summaries.append((is_prio, _node_score(best), max_w, fam, len(items), best, met_s, note))

    summaries.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
    shown = summaries[:max_families]
    lines = [
        "",
        "## L1 Method Family Index ({}/{}, use `query --family <name>` for details)".format(
            len(shown), len(summaries)
        ),
        "| Family | N | Best Node | Verdict/Status | Summary |",
        "|---|---:|---|---|---|",
    ]
    for _, _, _, fam, cnt, best, met_s, note in shown:
        lines.append(
            "| `{}` | {} | `{}` | {}/{} | {} — {} |".format(
                fam[:28],
                cnt,
                best.get("node_id"),
                best.get("critic_verdict") or "-",
                best.get("status") or "-",
                met_s,
                note.replace("|", "/"),
            )
        )
    if len(summaries) > max_families:
        lines.append(
            "*(+{} older families omitted; use `research_state.py query --family <name>` to inspect)*".format(
                len(summaries) - max_families
            )
        )
    return lines


def format_summary_text(
    bridge: NASBridge,
    spec: Dict[str, Any],
    tree: Dict[str, Any],
    runtime: Optional[Dict[str, Any]] = None,
    show_reserve: bool = False,
    journal_tail_lines: int = 40,
    focus_ids=None,
    max_gpus: Optional[int] = None,
) -> str:
    """Render compact NAS state summary in Python (0 LLM tokens; reusable by CLI and daemon prompts)."""
    paths = ar_paths(bridge)
    if runtime is None:
        runtime = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
    journal_text = bridge.read_text(paths["journal"], default="")
    journal_lines = journal_text.splitlines()[-journal_tail_lines:] if journal_tail_lines > 0 else []

    primary_key = spec.get("primary_metric", "primary_metric")
    direction = spec.get("direction", "maximize")
    base_a = find_stage_a_baseline(tree, primary_key)
    base_b = find_stage_b_baseline(tree, primary_key)

    lines = [
        "# CCF-A Autoresearch Compact State Summary",
        "- Research mode: " + str(spec.get("research_mode", "legacy conservative")),
        "- **Title**: {} | **Venue**: {} | **Domain**: {}".format(
            spec.get("title"), spec.get("venue"), spec.get("domain")
        ),
        "- **NAS Project**: `{}` | **Repo**: `{}` | **GitHub**: `{}`".format(
            spec.get("project_dir"),
            spec.get("repo_dir"),
            spec.get("github_repo") or "(not confirmed)",
        ),
        "- **Primary Metric**: `{}` ({}) | **Stage-A Min Gain**: `{}`".format(
            primary_key, direction, spec.get("stage_a_min_gain")
        ),
        "- **Epoch Policy**: {}".format(spec.get("epoch_policy")),
        "- **Runtime**: wave={} phase={} active_run_ids={} active_nodes={}".format(
            runtime.get("wave", 0),
            runtime.get("phase", "IDLE"),
            runtime.get("active_run_ids", []),
            runtime.get("active_node_ids", []),
        ),
        "- **Baselines**: Stage-A=`{}` | Stage-B=`{}`".format(base_a, base_b),
    ]

    sched_cfg = policy.resolve_scheduling_config(spec)
    eff_gpus = int(max_gpus) if max_gpus is not None else int(spec.get("max_gpus") or 1)
    sched_state = policy.analyze_scheduling_state(
        tree,
        spec,
        int(runtime.get("wave", 0) or 0) + 1,
        max_gpus=eff_gpus,
        sched_cfg=sched_cfg,
    )
    extra_focus_ids = (
        set(sched_state.get("starved_p0") or [])
        | set(sched_state.get("graduation_ready_ids") or [])
        | set(sched_state.get("stage_b_pending") or [])
        | {x["root"] for x in (sched_state.get("active_focus_lineages") or [])}
    )
    focused = focus_ids is not None
    keep = focus_for_wave(tree, runtime, focus_ids, extra_ids=extra_focus_ids) if focused else None
    if focused:
        lines.append("Focused history {}/{} nodes. Active IDs, slice winners and reserve computed on full tree. "
                     "Check omitted evidence in .autoresearch/tree.json before deciding or repeating work.".format(
                         len(keep), len(tree.get("nodes", {}))))
        if journal_lines and len("\n".join(journal_lines)) > 2400:
            journal_lines = ["[Earlier text omitted, see journal.md]", "\n".join(journal_lines)[-2400:]]
    # Daemon injects the active directives separately.
    hitl_block = format_human_directives_block(bridge, paths)
    if hitl_block and not focused:
        lines.extend(["", hitl_block])

    lines.extend([
        "",
        "## Solution Tree Nodes",
        "| Node | Parent | Tier | Stage | Status | Metric | Delta | History | Strikes | Grok/Unconv | Serendipity | Verdict | Stage-B OK |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---|---|---|---|",
    ])

    for nid, n in tree.get("nodes", {}).items():
        if focused and nid not in keep:
            continue
        m = n.get("metrics") or {}
        val = m.get(primary_key, m.get("primary_metric"))
        ref_base = base_a if n.get("stage") == "A" else base_b
        delta_str = "-"
        if isinstance(val, (int, float)) and ref_base is not None and not n.get("is_baseline"):
            delta_str = "{:+.5f}".format(metric_delta(float(val), float(ref_base), direction))
        val_str = "-" if val is None else "{:.5f}".format(float(val))
        hist = n.get("run_history") or []
        hist_str = "-"
        if len(hist) >= 2:
            ep_seq = "->".join(str(h.get("epochs_completed", "?")) for h in hist[-3:])
            hist_str = "{} ({}ep)".format(len(hist), ep_seq)
        elif len(hist) == 1:
            hist_str = "1 ({}ep)".format(hist[0].get("epochs_completed", "?"))

        lines.append(
            "| `{}` | `{}` | T{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                nid,
                n.get("parent_id") or "-",
                n.get("tier", 1),
                n.get("stage", "A"),
                n.get("status", "pending"),
                val_str,
                delta_str,
                hist_str,
                n.get("strikes", 0),
                "YES" if n.get("unconverged_or_grokking_flag") else "no",
                "YES" if n.get("serendipity_flag") else "no",
                n.get("critic_verdict") or "-",
                "YES" if n.get("approve_stage_b") else "no",
            )
        )

    if focused:
        for nid in sorted(keep):
            panel = tree["nodes"][nid].get("stage_e") or {}
            if panel:
                lines.append("Stage E development only {} wave={} signals={} gains={}".format(
                    nid, panel.get("wave"), panel.get("signals"), panel.get("gains")))
    champs = compute_slice_champions(tree)
    if champs:
        lines.append("")
        lines.append("## Per-Slice Champions (Check for Cross-Branch Synthesis Before PIVOT)")
        lines.append("| Diagnostic Slice | Direction | Champion Node | Stage | Value | Verdict |")
        lines.append("|---|---|---|---|---:|---|")
        for sk, info in sorted(champs.items()):
            lines.append(
                "| `{}` | {} | `{}` | {} | {:.5f} | {} |".format(
                    sk,
                    info["direction"],
                    info["node_id"],
                    info["stage"],
                    info["value"],
                    info["verdict"],
                )
            )

    # Lazy Reserve Pool rendering: hidden while active frontier still has live work!
    active_frontier = get_active_frontier_nodes(tree)
    parked_nodes = get_reserve_pool_nodes(tree)
    lines.append("")
    lines.append("## Scheduling & Governance Status")
    focus_items = [
        "{}({} wait={}w{})".format(
            x["root"], x["verdict"], x["wait_waves"], " P0-STARVED" if x["starved_p0"] else ""
        )
        for x in sched_state["active_focus_lineages"]
    ]
    lines.append(
        "- **Active Focus WIP**: `{}/{}` | Lineages: {}".format(
            sched_state["active_focus_count"],
            sched_state["max_active_focus"],
            ", ".join(focus_items) if focus_items else "(none)",
        )
    )
    if sched_state.get("wip_overflow_transition"):
        lines.append(
            "- **[WIP 过渡期 / WIP_TRANSITION]**: 当前已有 `{}/{}` 条历史在研谱系（超额 `{}` 条）。"
            "过渡期内冻结新增焦点谱系（新候选请 `PARK` 入池），不强拆已有历史谱系；请优先推进/收尾或将最弱 `{}` 条改判 `PARK` 降至 <= `{}` 后自动退出过渡期。".format(
                sched_state["active_focus_count"],
                sched_state["max_active_focus"],
                sched_state["wip_excess"],
                sched_state["wip_excess"],
                sched_state["max_active_focus"],
            )
        )
    if sched_state.get("starved_p0"):
        lines.append(
            "- **P0 STARVED (MUST DISPATCH NEXT)**: `{}` (waited >= {} waves)".format(
                ", ".join(sched_state["starved_p0"]), sched_state["max_wait_waves"]
            )
        )
    if sched_state.get("graduation_ready"):
        g_desc = [
            "{}(root={}, {} | slots={}/{})".format(
                g["node_id"],
                g["root"],
                g["reason"],
                sched_state.get("stage_b_slots_remaining", 0),
                sched_state.get("max_stage_b_candidates", 4),
            )
            for g in sched_state["graduation_ready"]
        ]
        lines.append(
            "- **Graduation Ready (Must Review for Stage-B)**: {}".format("; ".join(g_desc))
        )
    if sched_state.get("stage_b_pending"):
        lines.append(
            "- **Stage-B Approved Pending Execution**: `{}`".format(
                ", ".join(sched_state["stage_b_pending"])
            )
        )
    b_suite_names = [e["name"] for e in policy.parse_suite_entries(spec.get("stage_b_suites"))]
    c_suite_names = [e["name"] for e in policy.parse_suite_entries(spec.get("stage_c_blind_suites"))]
    if b_suite_names or c_suite_names:
        lines.append(
            "- **Authorized Validation Suites**: Stage-B=`{}` | Stage-C(Blind)=`{}`".format(
                b_suite_names, c_suite_names
            )
        )
    lines.append(
        "- **Exploration Cadence**: `{}/{}` waves since fresh family{} | **Reserve**: `{}/{}` (max auto-revisits={})".format(
            sched_state["waves_since_new_family"],
            sched_state["new_family_cadence"],
            " (**NEW FAMILY DUE!**)" if sched_state["new_family_due"] else "",
            len(parked_nodes),
            sched_cfg["reserve_capacity"],
            sched_cfg["max_auto_revisits"],
        )
    )
    if sched_cfg.get("pareto_protection", True):
        pareto_notes = []  # type: List[str]
        for nid, n in (tree.get("nodes") or {}).items():
            if (
                not n.get("is_baseline")
                and str(n.get("status") or "") in ("completed", "keep", "milestone")
                and not n.get("critic_verdict")
            ):
                pp = evaluate_pareto_protection(spec, tree, n)
                if pp["protected"]:
                    pareto_notes.append("{} [{}]".format(nid, ", ".join(pp["reasons"][:3])))
        if pareto_notes:
            lines.append(
                "- **Pareto 保护提示（未评审候选）**: {} *(提示：请结合样本量与方差判断，避免小切片随机噪声占满 `M`；若确认系噪声/无效增益，可附 `--pareto-override-reason` 覆盖)*".format(
                    "; ".join(pareto_notes)
                )
            )

    lines.append("")
    if not parked_nodes:
        lines.append("- **Active Frontier**: `{}` | **Reserve Pool**: `0/{}` parked.".format(
            active_frontier or "EXHAUSTED", sched_cfg["reserve_capacity"]
        ))
    elif active_frontier and not show_reserve:
        lines.append(
            "- **Active Frontier**: `{}` | **Reserve Pool**: `{}/{}` parked candidate(s) "
            "*(deferred/hidden while active frontier has work; auto-expands when frontier is exhausted or focus slot opens, or pass `--show-reserve`)*.".format(
                active_frontier, len(parked_nodes), sched_cfg["reserve_capacity"]
            )
        )
    else:
        reason_hdr = "Active Frontier Exhausted" if not active_frontier else "Explicitly Requested"
        lines.append("## Reserve Pool (Auto-Expanded: {} — Consider `reopen-node` for Re-evaluation)".format(reason_hdr))
        lines.append("| Node | Priority | Park Reason | Reopen Trigger | Metric | Slice/Scaling Evidence | Revisits |")
        lines.append("|---|---:|---|---|---:|---|---:|")
        for pn in parked_nodes:
            pm = pn.get("metrics") or {}
            pval = pm.get(primary_key, pm.get("primary_metric"))
            pval_s = "-" if pval is None else "{:.5f}".format(float(pval))
            ev_s = (pn.get("slice_evidence") or pn.get("scaling_evidence") or "-").replace("|", "/")
            lines.append(
                "| `{}` | {:.2f} | `{}` | {} | {} | {} | {}/{} |".format(
                    pn.get("node_id"),
                    float(pn.get("park_priority", 3.0) or 3.0),
                    pn.get("park_reason") or "-",
                    (pn.get("reopen_trigger") or "-").replace("|", "/"),
                    pval_s,
                    ev_s,
                    int(pn.get("revisit_count", 0)),
                    sched_cfg["max_auto_revisits"],
                )
            )

    preserve_full_ids = (
        set(sched_state.get("starved_p0") or [])
        | set(sched_state.get("stage_b_pending") or [])
        | set(sched_state.get("graduation_ready_ids") or [])
    )
    lines.extend(format_family_index(tree, spec, max_families=15, priority_ids=preserve_full_ids))

    history = tree.get("reviews", [])
    cur_rt_wave = int(runtime.get("wave", 0) or 0)
    latest_by_node = {}  # type: Dict[str, Dict[str, Any]]
    for r in history:
        rnid = str(r.get("node_id") or "")
        if rnid:
            latest_by_node[rnid] = r
    selected = []  # type: List[Dict[str, Any]]
    seen_rev = set()
    tail_start = max(0, len(history) - 5)
    for i, r in enumerate(history):
        if i >= tail_start or int(r.get("wave") or 0) >= cur_rt_wave:
            selected.append(r)
            seen_rev.add(id(r))
    # Guarantee actionable pending/starved/graduation directives are NEVER dropped or truncated
    for pid in sorted(preserve_full_ids):
        lr = latest_by_node.get(pid)
        if lr is not None and id(lr) not in seen_rev:
            selected.append(lr)
            seen_rev.add(id(lr))
    selected.sort(key=lambda r: (int(r.get("wave") or 0), str(r.get("timestamp") or "")))
    if selected:
        lines.append("")
        lines.append("## Recent Critic Directives")
        for r in selected:
            rnid = str(r.get("node_id") or "")
            raw_dir = str(r.get("directive") or "")
            keep_full = (int(r.get("wave") or 0) >= cur_rt_wave) or (rnid in preserve_full_ids)
            if not keep_full and len(raw_dir) > 220:
                disp_dir = raw_dir[:220] + " ... [full: reviews/{}]".format(r.get("file", ""))
            else:
                disp_dir = raw_dir
            lines.append(
                "- Wave {:03d} `{}` -> **{}** (approve_stage_b={}): {}".format(
                    r.get("wave", 0),
                    rnid,
                    r.get("verdict"),
                    r.get("approve_stage_b"),
                    disp_dir,
                )
            )

    if journal_lines:
        lines.append("")
        lines.append("## Recent Journal Tail")
        lines.extend(journal_lines)

    return "\n".join(lines)


def build_mission_digest(bridge: NASBridge, paths: Dict[str, str], max_chars: int = 2400) -> str:
    """Build a compact 0-token Mission Charter digest preserving core constraints & soft preferences."""
    if not bridge.isfile(paths["mission"]):
        return "(no mission.md found)"
    raw = bridge.read_text(paths["mission"], default="")
    has_fm, meta, body, _ = parse_mission_frontmatter(raw)
    chunks = []  # type: List[str]
    if has_fm and meta:
        chunks.append(
            "- Venue: `{}` | Metric: `{}` (`{}`) | Secondary: `{}` | Eval Locks: `{}`".format(
                meta.get("venue", ""),
                meta.get("primary_metric", ""),
                meta.get("direction", ""),
                ", ".join(_as_str_list(meta.get("secondary_metrics"))) or "none",
                ", ".join(_as_str_list(meta.get("eval_files"))) or "none",
            )
        )
        chunks.append(
            "- NAS Repo: `{}` | Dataset: `{}` (key=`{}`) | Env: `{}` | Cmd: `{}`".format(
                meta.get("repo_dir", ""),
                meta.get("dataset_nas_path", ""),
                meta.get("dataset_key", ""),
                meta.get("conda_env", ""),
                meta.get("run_cmd_template", ""),
            )
        )
        b_suites = [e["name"] for e in policy.parse_suite_entries(meta.get("stage_b_suites"))]
        c_suites = [e["name"] for e in policy.parse_suite_entries(meta.get("stage_c_blind_suites"))]
        if b_suites or c_suites:
            chunks.append(
                "- Stage-B Suites: `{}` | Stage-C Blind Suites: `{}`".format(
                    ", ".join(b_suites) or "none",
                    ", ".join(c_suites) or "none",
                )
            )
    sections = _extract_markdown_sections(body)
    for label, kws, cap in (
        ("Problem", ("论文定位", "科学问题", "痛点", "problem"), 500),
        ("Stage-A/B", ("stage-a", "stage-b", "小规模", "全量", "口径"), 560),
        ("Boundaries", ("可修改", "边界", "禁区", "boundary", "constraint"), 560),
    ):
        txt = _find_section_text(sections, kws)
        if txt:
            one_line = re.sub(r"\s+", " ", txt).strip()[:cap]
            chunks.append("- **{}**: {}".format(label, one_line))
    return "\n".join(chunks)[:max_chars]


def cmd_query(args: argparse.Namespace) -> int:
    """Read-only L2 targeted history lookup (replaces ad-hoc cat/rg dumps across full NAS archives)."""
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    nodes = tree.get("nodes") or {}
    reviews = tree.get("reviews") or []

    want_nodes = {x.strip() for x in (args.nodes or "").split(",") if x.strip()}
    fam_q = (args.family or "").strip().casefold()
    kw_q = (args.keyword or "").strip().casefold()
    top_k = int(args.top_stage_e or 0)

    matched_ids = []  # type: List[str]
    seen_ids = set()

    def _add(nid: str) -> None:
        if nid in nodes and nid not in seen_ids:
            matched_ids.append(nid)
            seen_ids.add(nid)

    if want_nodes:
        for nid in sorted(want_nodes):
            _add(nid)

    if top_k > 0:
        ranked_se = []
        for nid, n in nodes.items():
            se = n.get("stage_e") if isinstance(n.get("stage_e"), dict) else {}
            g = se.get("gains") if isinstance(se.get("gains"), dict) else {}
            mb = g.get("macro_bacc")
            if _is_finite_number(mb):
                ranked_se.append((float(mb), nid))
        ranked_se.sort(reverse=True)
        for _, nid in ranked_se[:top_k]:
            _add(nid)

    if fam_q or kw_q:
        for nid, n in nodes.items():
            fam = str(n.get("method_family") or "").casefold()
            if fam_q and fam_q not in fam:
                continue
            if kw_q:
                blob = " ".join(
                    str(n.get(k) or "")
                    for k in ("node_id", "title", "hypothesis", "bottleneck", "critic_rationale", "critic_directive", "method_family")
                ).casefold()
                if kw_q not in blob:
                    continue
            _add(nid)

    if not (want_nodes or fam_q or kw_q or top_k > 0):
        # Default compact overview when no filter is supplied
        for nid in list(nodes.keys())[-10:]:
            _add(nid)

    latest_rev = {}  # type: Dict[str, Dict[str, Any]]
    for r in reviews:
        rnid = str(r.get("node_id") or "")
        if rnid:
            latest_rev[rnid] = r

    records = []  # type: List[Dict[str, Any]]
    pk = spec.get("primary_metric", "primary_metric")
    for nid in matched_ids:
        n = nodes[nid]
        se = n.get("stage_e") if isinstance(n.get("stage_e"), dict) else {}
        rec = {
            "node_id": nid,
            "parent_id": n.get("parent_id"),
            "stage": n.get("stage"),
            "status": n.get("status"),
            "verdict": n.get("critic_verdict"),
            "method_family": n.get("method_family", ""),
            "title": n.get("title", ""),
            "primary_metric": (n.get("metrics") or {}).get(pk, (n.get("metrics") or {}).get("primary_metric")),
            "stage_e_gains": se.get("gains", {}) if se else {},
            "stage_e_signals": se.get("signals", []) if se else [],
            "fidelity_verified": bool(n.get("fidelity_verified", False)),
            "hypothesis": str(n.get("hypothesis") or "")[:300],
        }
        if args.include_reviews and nid in latest_rev:
            lr = latest_rev[nid]
            rec["latest_review"] = {
                "wave": lr.get("wave"),
                "verdict": lr.get("verdict"),
                "file": lr.get("file"),
                "rationale": str(lr.get("rationale") or "")[:400],
                "directive": str(lr.get("directive") or "")[:500],
            }
        records.append(rec)

    max_chars = max(400, int(args.max_chars or 3600))
    if args.format == "json":
        out_s = json.dumps({"matched": len(records), "nodes": records}, indent=2, ensure_ascii=False)
        print(out_s[:max_chars])
        return 0

    lines = ["=== Query Results (matched={}) ===".format(len(records))]
    for rec in records:
        se_s = ""
        if rec["stage_e_gains"]:
            g = rec["stage_e_gains"]
            se_s = " | E dBAcc={:+.2f}% dAUC={:+.2f}% dWorst={:+.2f}% sigs={}".format(
                100.0 * float(g.get("macro_bacc", 0.0) or 0.0),
                100.0 * float(g.get("macro_auroc", 0.0) or 0.0),
                100.0 * float(g.get("worst_domain", 0.0) or 0.0),
                rec["stage_e_signals"],
            )
        lines.append(
            "- `{}` (fam=`{}`, parent=`{}`, {}/{}, fid={}): {} | {}={}{}".format(
                rec["node_id"],
                rec["method_family"] or "-",
                rec["parent_id"] or "-",
                rec["verdict"] or "-",
                rec["status"] or "-",
                rec["fidelity_verified"],
                rec["title"],
                pk,
                rec["primary_metric"],
                se_s,
            )
        )
        if rec["hypothesis"]:
            lines.append("  hyp: {}".format(rec["hypothesis"]))
        if "latest_review" in rec:
            lr = rec["latest_review"]
            lines.append(
                "  rev W{} ({}) [reviews/{}]: {} | dir={}".format(
                    lr["wave"], lr["verdict"], lr["file"], lr["rationale"], lr["directive"]
                )
            )
    text_out = "\n".join(lines)
    if len(text_out) > max_chars:
        text_out = text_out[: max_chars - 32] + "\n... [truncated; raise --max-chars]"
    print(text_out)
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    runtime = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
    print(
        format_summary_text(
            bridge,
            spec,
            tree,
            runtime=runtime,
            show_reserve=bool(getattr(args, "show_reserve", False)),
            journal_tail_lines=40,
        )
    )
    return 0


def cmd_runtime(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    state = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
    if args.action == "get":
        print(json.dumps(state, indent=2, ensure_ascii=False))
        return 0
    if args.phase is not None:
        state["phase"] = args.phase
    if args.wave is not None:
        state["wave"] = int(args.wave)

    runs = list(state.get("active_run_ids", []))
    if args.clear_runs:
        runs = []
    if args.active_run_ids is not None:
        runs = [x.strip() for x in args.active_run_ids.split(",") if x.strip()]
    if args.active_run_id is not None:
        rid = args.active_run_id.strip()
        if rid == "":
            runs = []
        elif rid not in runs:
            runs.append(rid)
    if args.add_run_id:
        for item in args.add_run_id.split(","):
            rid = item.strip()
            if rid and rid not in runs:
                runs.append(rid)
    if args.remove_run_id:
        rem = set(x.strip() for x in args.remove_run_id.split(",") if x.strip())
        runs = [r for r in runs if r not in rem]

    state["active_run_ids"] = runs
    state["active_run_id"] = runs[0] if runs else ""
    if args.active_nodes is not None:
        state["active_node_ids"] = [
            x.strip() for x in args.active_nodes.split(",") if x.strip()
        ]
    state["updated_at"] = now_iso()
    bridge.write_json_atomic(paths["runtime"], state)
    print(json.dumps(state, indent=2, ensure_ascii=False))
    return 0


def cmd_append_journal(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    entry = "\n## [{}] {}\n\n{}\n".format(now_iso(), args.heading, args.body.strip())
    bridge.append_text(paths["journal"], entry)
    print(json.dumps({"appended": paths["journal"], "heading": args.heading}))
    return 0


def _mermaid_safe(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ").strip()[:56]


def render_all_docs(
    bridge: NASBridge, spec: Dict[str, Any], tree: Dict[str, Any]
) -> Dict[str, str]:
    """Generate clean GitHub-ready research curation docs inside <repo_dir>/research/."""
    repo_dir = spec.get("repo_dir", bridge.join("repo"))
    out_dir = posixpath.join(repo_dir, "research")
    bridge.mkdir_p(out_dir)

    primary_key = spec.get("primary_metric", "primary_metric")
    direction = spec.get("direction", "maximize")
    base_a = find_stage_a_baseline(tree, primary_key)
    base_b = find_stage_b_baseline(tree, primary_key)
    nodes = tree.get("nodes", {})

    # 1. TREE.md
    m_lines = [
        "# Research Solution Tree: {}".format(spec.get("title", "")),
        "",
        "Updated: `{}` | Target Venue: `{}` | Primary Metric: `{}` ({})".format(
            now_iso(), spec.get("venue", ""), primary_key, direction
        ),
        "",
        "```mermaid",
        "flowchart TD",
    ]
    for nid, n in nodes.items():
        m = n.get("metrics") or {}
        val = m.get(primary_key, m.get("primary_metric"))
        val_s = "-" if val is None else "{:.4f}".format(float(val))
        verdict = n.get("critic_verdict") or n.get("status", "pending")
        label = "{} [T{}/S{}] {} ({})".format(
            nid, n.get("tier", 1), n.get("stage", "A"), val_s, verdict
        )
        safe_id = "".join(c if c.isalnum() or c == "_" else "_" for c in nid)
        m_lines.append('    {}["{}"]'.format(safe_id, _mermaid_safe(label)))
        pid = n.get("parent_id")
        if pid and pid in nodes:
            safe_pid = "".join(c if c.isalnum() or c == "_" else "_" for c in pid)
            m_lines.append("    {} --> {}".format(safe_pid, safe_id))
    m_lines.append("```")
    m_lines.append("")
    m_lines.append("## Node Directory")
    for nid, n in nodes.items():
        extras = []  # type: List[str]
        if n.get("coupled_components"):
            extras.append("coupled={}".format("+".join(n["coupled_components"])))
        if n.get("calibration_bracket"):
            extras.append("calib={}".format(n["calibration_bracket"]))
        if n.get("serendipity_flag"):
            extras.append("SERENDIPITY: {}".format(n.get("serendipity_note", "")))
        extra_s = (" | " + "; ".join(extras)) if extras else ""
        m_lines.append(
            "- **`{}`** (Tier-{}, Stage-{}, `{}`): {} — *Hypothesis*: {}{}".format(
                nid,
                n.get("tier", 1),
                n.get("stage", "A"),
                n.get("critic_verdict") or n.get("status"),
                n.get("title", ""),
                n.get("hypothesis", ""),
                extra_s,
            )
        )
    tree_md_path = posixpath.join(out_dir, "TREE.md")
    bridge.write_text_atomic(tree_md_path, "\n".join(m_lines) + "\n")

    # 2. PROTOCOL.md
    p_lines = [
        "# Experiment Protocol & Anti-Cheating Locks",
        "",
        "- **Topic**: {}".format(spec.get("title", "")),
        "- **Target Venue**: {}".format(spec.get("venue", "")),
        "- **Domain**: {}".format(spec.get("domain", "")),
        "- **GitHub Target Repo**: `{}` (tracking branch: `{}`)".format(
            spec.get("github_repo") or "(not configured)",
            spec.get("github_tracking_branch") or "research/log",
        ),
        "- **Primary Metric**: `{}` (`{}`)".format(primary_key, direction),
        "- **Secondary Metrics**: `{}`".format(
            ", ".join(spec.get("secondary_metrics") or []) or "None"
        ),
        "- **Stage-A -> Stage-B Promotion Paths**: Primary gain >= `{}` OR targeted slice gain (primary drop <= `{}`) OR verified multi-scale Scaling-Slope evidence + Critic `DEEPEN`".format(
            spec.get("stage_a_min_gain"), spec.get("stage_a_max_primary_drop")
        ),
        "- **Epoch & Grokking Policy**: {}".format(spec.get("epoch_policy", "")),
        "- **Novelty Policy**: {}".format(spec.get("novelty_policy", "")),
        "",
        "## Locked Evaluation / Split Files (SHA256)",
    ]
    locks = spec.get("eval_locks") or {}
    if locks:
        for k, v in sorted(locks.items()):
            p_lines.append("- `{}`: `{}`".format(k, v))
    else:
        p_lines.append("- *(None configured yet)*")
    proto_path = posixpath.join(out_dir, "PROTOCOL.md")
    bridge.write_text_atomic(proto_path, "\n".join(p_lines) + "\n")

    # 3. EXPERIMENTS.md
    def _table_for_stage(stage_code: str, base_val: Optional[float]) -> List[str]:
        rows = [
            "| Node | Tier | Status | Metric (`{}`) | Delta vs Base | Epochs History | Grok/Serend | Verdict | Evidence (Slice / Scaling) |".format(
                primary_key
            ),
            "|---|---:|---|---:|---:|---|---|---|---|",
        ]
        for nid, n in nodes.items():
            if n.get("stage") != stage_code:
                continue
            m = n.get("metrics") or {}
            val = m.get(primary_key, m.get("primary_metric"))
            val_s = "-" if val is None else "{:.5f}".format(float(val))
            d_s = "-"
            if isinstance(val, (int, float)) and base_val is not None and not n.get("is_baseline"):
                d_s = "{:+.5f}".format(metric_delta(float(val), float(base_val), direction))
            hist = n.get("run_history") or []
            ep_hist = "->".join(str(h.get("epochs_completed", "?")) for h in hist[-4:]) or "-"
            flags = []  # type: List[str]
            if n.get("unconverged_or_grokking_flag"):
                flags.append("GROK")
            if n.get("serendipity_flag"):
                flags.append("SEREND")
            ev_parts = []  # type: List[str]
            if n.get("slice_evidence"):
                ev_parts.append("Slice: " + str(n["slice_evidence"]))
            if n.get("scaling_evidence"):
                ev_parts.append("Scaling: " + str(n["scaling_evidence"]))
            if n.get("serendipity_note"):
                ev_parts.append("Serendipity: " + str(n["serendipity_note"]))
            rows.append(
                "| `{}` | T{} | {} | {} | {} | {} | {} | {} | {} |".format(
                    nid,
                    n.get("tier", 1),
                    n.get("status", "pending"),
                    val_s,
                    d_s,
                    ep_hist,
                    ",".join(flags) or "-",
                    n.get("critic_verdict") or "-",
                    (" ; ".join(ev_parts) or "-").replace("|", "/"),
                )
            )
        return rows

    e_lines = [
        "# Key Experiment Results",
        "",
        "## Stage-A Small-Scale Pilots (Full Convergence, Width-Scaled & Scaling Probes)",
    ]
    e_lines.extend(_table_for_stage("A", base_a))
    e_lines.append("")
    e_lines.append("## Stage-B Large-Scale / Full-Benchmark Runs (Gate-Verified)")
    e_lines.extend(_table_for_stage("B", base_b))

    champs = compute_slice_champions(tree)
    if champs:
        e_lines.append("")
        e_lines.append("## Per-Slice Champions (Cross-Branch Synthesis Map)")
        e_lines.append("| Diagnostic Slice | Direction | Champion Node | Stage | Value | Verdict |")
        e_lines.append("|---|---|---|---|---:|---|")
        for sk, info in sorted(champs.items()):
            e_lines.append(
                "| `{}` | {} | `{}` | {} | {:.5f} | {} |".format(
                    sk,
                    info["direction"],
                    info["node_id"],
                    info["stage"],
                    info["value"],
                    info["verdict"],
                )
            )
    parked_nodes = get_reserve_pool_nodes(tree)
    if parked_nodes:
        e_lines.append("")
        e_lines.append("## Reserve Pool (Parked High-Potential Candidates for Deferred Re-Evaluation)")
        e_lines.append("| Node | Priority | Park Reason | Reopen Trigger | Metric | Slice/Scaling Evidence | Revisits |")
        e_lines.append("|---|---:|---|---|---:|---|---:|")
        for pn in parked_nodes:
            pm = pn.get("metrics") or {}
            pval = pm.get(primary_key, pm.get("primary_metric"))
            pval_s = "-" if pval is None else "{:.5f}".format(float(pval))
            ev_s = (pn.get("slice_evidence") or pn.get("scaling_evidence") or "-").replace("|", "/")
            e_lines.append(
                "| `{}` | {:.2f} | `{}` | {} | {} | {} | {}/1 |".format(
                    pn.get("node_id"),
                    float(pn.get("park_priority", 3.0) or 3.0),
                    pn.get("park_reason") or "-",
                    (pn.get("reopen_trigger") or "-").replace("|", "/"),
                    pval_s,
                    ev_s,
                    int(pn.get("revisit_count", 0)),
                )
            )
    exp_path = posixpath.join(out_dir, "EXPERIMENTS.md")
    bridge.write_text_atomic(exp_path, "\n".join(e_lines) + "\n")

    # 4. DECISIONS.md
    d_lines = [
        "# Critic Decisions, Discovery Alerts & Negative-Result Post-Mortems",
        "",
        "All verdicts below come from isolated read-only Area Chair critic reviews.",
        "",
    ]
    reviews = tree.get("reviews", [])
    if not reviews:
        d_lines.append("*(No critic reviews recorded yet.)*")
    else:
        for r in reversed(reviews):
            d_lines.append(
                "## Wave {:03d} — `{}` -> **{}** (Stage-B Approved: `{}`, Fidelity Verified: `{}`)".format(
                    r.get("wave", 0),
                    r.get("node_id"),
                    r.get("verdict"),
                    r.get("approve_stage_b"),
                    r.get("fidelity_verified", False),
                )
            )
            d_lines.append(
                "- **Time**: `{}` | **Scores**: `{}`".format(
                    r.get("timestamp", ""),
                    json.dumps(r.get("scores") or {}, ensure_ascii=False),
                )
            )
            d_lines.append("- **Rationale**: {}".format(r.get("rationale", "")))
            d_lines.append("- **Next-Wave Directive**: {}".format(r.get("directive", "")))
            d_lines.append("")
    dec_path = posixpath.join(out_dir, "DECISIONS.md")
    bridge.write_text_atomic(dec_path, "\n".join(d_lines) + "\n")

    return {
        "TREE.md": tree_md_path,
        "PROTOCOL.md": proto_path,
        "EXPERIMENTS.md": exp_path,
        "DECISIONS.md": dec_path,
    }


def cmd_render_docs(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    written = render_all_docs(bridge, spec, tree)
    print(json.dumps({"rendered": written}, indent=2, ensure_ascii=False))
    return 0


def _normalize_gh_slug(raw: str) -> str:
    """Normalize `owner/repo`, HTTPS, or SSH GitHub URLs to lowercase `owner/repo` for safe comparison."""
    s = (raw or "").strip()
    if not s:
        return ""
    for prefix in ("https://github.com/", "http://github.com/", "git@github.com:", "ssh://git@github.com/"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
            break
    if s.endswith(".git"):
        s = s[:-4]
    return s.strip("/").lower()


def cmd_sync_github(args: argparse.Namespace) -> int:
    """Safely commit & push curated research/ docs to a dedicated tracking branch without touching main."""
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    repo_dir = spec.get("repo_dir", bridge.join("repo"))
    tracking_branch = args.branch or spec.get("github_tracking_branch") or "research/log"
    target_gh = (args.github_repo or spec.get("github_repo") or "").strip()

    if tracking_branch in ("main", "master"):
        print(
            "BLOCKED: Refusing to auto-push curated logs to '{}'. Use a dedicated tracking branch like 'research/log'.".format(
                tracking_branch
            ),
            file=sys.stderr,
        )
        return 2

    if args.push:
        if not target_gh or target_gh.lower() in ("none", "local", "local-only"):
            print(
                "BLOCKED: Target GitHub repo is not confirmed (github_repo='{}'). "
                "Ask the user which GitHub repo to sync to and pass --github-repo <owner/repo|url>.".format(
                    target_gh or "(empty)"
                ),
                file=sys.stderr,
            )
            return 2

    # Persist explicitly supplied --github-repo into spec.json if not yet set
    if args.github_repo and args.github_repo.strip() != spec.get("github_repo", ""):
        spec["github_repo"] = args.github_repo.strip()
        bridge.write_json_atomic(paths["spec"], spec)

    # Verify NAS repo's origin remote matches target_gh before pushing (prevent pushing to wrong repo!)
    if args.push and target_gh:
        expected_slug = _normalize_gh_slug(target_gh)
        rem_res = bridge.run_shell("git remote get-url origin 2>/dev/null || true", cwd=repo_dir, timeout=20)
        origin_url = (rem_res.stdout or "").strip()
        if origin_url:
            actual_slug = _normalize_gh_slug(origin_url)
            if expected_slug and actual_slug and expected_slug != actual_slug:
                print(
                    "BLOCKED (GitHub Repo Mismatch): NAS repo origin is '{}' ({}), "
                    "which does NOT match confirmed target '{} ' ({}). Refusing to push!".format(
                        origin_url, actual_slug, target_gh, expected_slug
                    ),
                    file=sys.stderr,
                )
                return 2
        else:
            # Set origin if repo has no origin yet and user explicitly confirmed target_gh
            remote_url = (
                target_gh
                if ("://" in target_gh or target_gh.startswith("git@"))
                else "https://github.com/{}.git".format(target_gh.strip("/"))
            )
            add_res = bridge.run_shell(
                "git remote add origin {}".format(shlex.quote(remote_url)),
                cwd=repo_dir,
                timeout=20,
            )
            if add_res.returncode != 0:
                print(
                    "ERROR configuring origin remote '{}': {}".format(
                        remote_url, add_res.stderr.strip()
                    ),
                    file=sys.stderr,
                )
                return 2

    render_all_docs(bridge, spec, tree)

    msg = args.message or "research: sync curated tree & decisions ({})".format(now_iso())
    wt_dir = posixpath.join(paths["root"], "runtime", "gh_sync_wt")
    cmd = (
        "set -euo pipefail; "
        "git rev-parse --is-inside-work-tree >/dev/null; "
        "rm -rf {wt}; "
        "git worktree prune; "
        "if git show-ref --verify --quiet refs/heads/{br}; then "
        "  git worktree add {wt} {br}; "
        "elif git show-ref --verify --quiet refs/remotes/origin/{br}; then "
        "  git worktree add -b {br} {wt} origin/{br}; "
        "else "
        "  git worktree add -b {br} {wt}; "
        "fi; "
        "mkdir -p {wt}/research && cp -f {repo}/research/*.md {wt}/research/; "
        "cd {wt} && git add research/*.md; "
        "if ! git diff --cached --quiet; then "
        "  G_NAME=\"$(git config user.name || true)\"; "
        "  G_EMAIL=\"$(git config user.email || true)\"; "
        "  C_ARGS=\"\"; "
        "  if [ -z \"$G_NAME\" ]; then C_ARGS=\"$C_ARGS -c user.name=ccf-autoresearch\"; fi; "
        "  if [ -z \"$G_EMAIL\" ]; then C_ARGS=\"$C_ARGS -c user.email=ccf-autoresearch@local\"; fi; "
        "  git $C_ARGS commit -m {msg}; "
        "  if [ {push} = '1' ]; then git push -u origin {br}; fi; "
        "  echo 'SYNCED'; "
        "else echo 'NO_CHANGES'; fi; "
        "cd {repo} && git worktree remove --force {wt} || rm -rf {wt}"
    ).format(
        wt=shlex.quote(wt_dir),
        br=shlex.quote(tracking_branch),
        repo=shlex.quote(repo_dir),
        msg=shlex.quote(msg),
        push="1" if args.push else "0",
    )
    res = bridge.run_shell(cmd, cwd=repo_dir, timeout=90)
    if res.returncode != 0:
        print(
            "ERROR syncing curated docs:\n{}\n{}".format(res.stdout, res.stderr),
            file=sys.stderr,
        )
        return res.returncode

    status = "synced" if "SYNCED" in res.stdout else "no_changes"
    print(
        json.dumps(
            {
                "status": status,
                "branch": tracking_branch,
                "pushed": bool(args.push and status == "synced"),
            },
            indent=2,
        )
    )
    return 0


VALID_PROFILES = ("economy", "balanced", "research-max", "research-ultra")
VALID_EFFORTS = ("low", "medium", "high", "xhigh", "ultra", "max")
SYNTHETIC_DATA_MARKERS = ("none", "synthetic", "builtin", "in-memory", "procedural")
FORBIDDEN_LOCAL_PATH_PREFIXES = (
    "/users/",
    "/volumes/",
    "/tmp/",
    "/var/folders/",
    "~/desktop",
    "~/documents",
    "~/downloads",
    "c:\\",
)
ANGLE_PLACEHOLDER_RE = re.compile(r"<[A-Za-z][A-Za-z0-9_|./ -]{0,36}>")
TODO_PLACEHOLDER_RE = re.compile(r"\b(?:TBD|TODO|FIXME)\b", re.IGNORECASE)
SHORT_EPOCH_NEGATION_RE = re.compile(
    r"(?:(?:不|非|而非|勿|严禁|禁止|避免|不要|无需|并非)\s*(?:人为|提前)?\s*"
    r"(?:截断|缩短|少跑)\s*(?:训练)?\s*(?:epoch|轮)|"
    r"(?:不|非|而非|勿|严禁|禁止|避免|不要)\s*(?:使用|做|做提前)?\s*early[\s-]*stop\w*|"
    r"\b(?:no|not|never|without|avoid)\s+(?:artificial\s+|premature\s+)?"
    r"(?:truncat\w*\s+(?:training\s+)?epochs?|short\s+epochs?|early[\s-]*stop\w*))",
    re.IGNORECASE,
)
SHORT_EPOCH_RE = re.compile(
    r"(?:\b[1-9]\s*epochs?\b|\b1[0-5]\s*epochs?\b|"
    r"只跑\s*\d+\s*(?:个)?\s*(?:epoch|轮)|"
    r"(?:截断|缩短|少跑)\s*(?:训练)?\s*(?:epoch|轮)|"
    r"truncate\s+epochs?|short\s+epochs?|early[\s-]*stop)",
    re.IGNORECASE,
)


def has_affirmative_short_epoch(text: str) -> bool:
    """Detect affirmative short-epoch truncation while ignoring explicit negations like '而非人为截断 Epoch'."""
    stripped = SHORT_EPOCH_NEGATION_RE.sub(" ", text or "")
    return bool(SHORT_EPOCH_RE.search(stripped))


def _strip_yaml_comment(raw: str) -> str:
    """Strip inline `# ...` comments outside single/double quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(raw):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or raw[idx - 1].isspace():
                return raw[:idx].rstrip()
    return raw.rstrip()


def _unquote_yaml_scalar(raw: str) -> str:
    s = _strip_yaml_comment(raw).strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def _parse_yaml_scalar_value(raw: str) -> Any:
    s = _strip_yaml_comment(raw).strip()
    if s == "" or s.lower() in ("null", "~"):
        return ""
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_unquote_yaml_scalar(part) for part in inner.split(",") if _unquote_yaml_scalar(part)]
    return s


def parse_mission_frontmatter(text: str) -> Tuple[bool, Dict[str, Any], str, List[str]]:
    """Zero-dep YAML frontmatter parser for mission.md (Python 3.7+ compatible)."""
    cleaned = (text or "").lstrip("\ufeff")
    lines = cleaned.splitlines()
    if not lines or lines[0].strip() != "---":
        return False, {}, cleaned, []

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() in ("---", "..."):
            end_idx = idx
            break
    if end_idx is None:
        return False, {}, cleaned, ["YAML frontmatter starts with `---` but has no closing `---`."]

    meta = {}  # type: Dict[str, Any]
    errors = []  # type: List[str]
    current_list_key = None  # type: Optional[str]
    for lineno, raw_line in enumerate(lines[1:end_idx], 2):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- "):
            if current_list_key is None:
                errors.append("Line {}: list item '{}' without parent key.".format(lineno, stripped))
                continue
            item = _unquote_yaml_scalar(stripped[2:])
            if item:
                meta.setdefault(current_list_key, []).append(item)
            continue
        if ":" not in raw_line:
            errors.append("Line {}: invalid frontmatter line '{}'.".format(lineno, stripped))
            continue
        key_part, val_part = raw_line.split(":", 1)
        key = key_part.strip()
        if not key:
            errors.append("Line {}: empty key.".format(lineno))
            continue
        if key in meta and key in ("research_mode","mode_confirmed_by_user","development_domains","confirmation_domains"):
            errors.append("Duplicate policy field: " + key)
        val_stripped = _strip_yaml_comment(val_part).strip()
        if val_stripped == "":
            meta[key] = []
            current_list_key = key
        else:
            parsed = _parse_yaml_scalar_value(val_part)
            meta[key] = parsed
            current_list_key = key if isinstance(parsed, list) else None

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return True, meta, body, errors


def _as_str_list(val: Any) -> List[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        return [x.strip() for x in val.split(",") if x.strip()]
    return []


def _parse_optional_int(val: Any) -> Tuple[Optional[int], bool]:
    if val is None or str(val).strip() == "" or str(val).strip().lower() in ("null", "none", "~"):
        return None, True
    try:
        iv = int(str(val).strip())
        return iv, True
    except Exception:
        return None, False


def _parse_optional_float(val: Any) -> Tuple[Optional[float], bool]:
    if val is None or str(val).strip() == "" or str(val).strip().lower() in ("null", "none", "~"):
        return None, True
    try:
        fv = float(str(val).strip())
        return fv, True
    except Exception:
        return None, False


def _find_placeholders(text: str) -> List[str]:
    hits = []  # type: List[str]
    for m in ANGLE_PLACEHOLDER_RE.findall(text or ""):
        if m not in hits:
            hits.append(m)
    for m in TODO_PLACEHOLDER_RE.findall(text or ""):
        tok = m.upper()
        if tok not in hits:
            hits.append(tok)
    for marker in ("/mnt/nas/...", "Stage-A = ...", "run_..."):
        if marker in (text or "") and marker not in hits:
            hits.append(marker)
    return hits


def _is_forbidden_local_path(path_str: str) -> bool:
    low = (path_str or "").strip().lower()
    if not low:
        return False
    for pref in FORBIDDEN_LOCAL_PATH_PREFIXES:
        if low.startswith(pref):
            return True
    if "/desktop/" in low or "/documents/" in low:
        return True
    return False


def _extract_markdown_sections(body: str) -> Dict[str, str]:
    sections = {"_intro": []}  # type: Dict[str, List[str]]
    cur = "_intro"
    for ln in (body or "").splitlines():
        if ln.lstrip().startswith(">"):
            # Skip instructional quote banner from mission-template.md
            continue
        if re.match(r"^\s*##\s+", ln):
            cur = ln.lstrip("# ").strip()
            sections.setdefault(cur, [])
        else:
            sections.setdefault(cur, []).append(ln)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _find_section_text(sections: Dict[str, str], keywords: Tuple[str, ...]) -> str:
    matched = []  # type: List[str]
    for heading, content in sections.items():
        h_low = heading.lower()
        if any(kw.lower() in h_low for kw in keywords):
            matched.append(content)
    return "\n".join(matched).strip()


def validate_mission_text(
    text: str,
    bridge: Optional[NASBridge] = None,
    offline: bool = False,
    strict: bool = False,
    daemon_args: Optional[Any] = None,
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate a CCF-A Mission Charter (Red blockers vs. Yellow quality warnings + Live NAS pre-flight)."""
    red = []  # type: List[Dict[str, str]]
    yellow = []  # type: List[Dict[str, str]]
    preflight = []  # type: List[Dict[str, Any]]

    def add_red(field: str, message: str, suggestion: str) -> None:
        red.append({"field": field, "message": message, "suggestion": suggestion})

    def add_yellow(field: str, message: str, suggestion: str) -> None:
        yellow.append({"field": field, "message": message, "suggestion": suggestion})

    has_fm, meta, body, parse_errs = parse_mission_frontmatter(text)
    for issue in policy.mode_issues(meta, spec, daemon_args):
        add_red("research_mode", issue, "请用户明确选择保守或激进模式，禁止推断或默认。")
    for pe in parse_errs:
        add_red("frontmatter", pe, "检查顶部 `---` YAML 块的缩进和冒号格式（参考 references/mission-template.md）。")

    if not has_fm:
        add_red(
            "frontmatter",
            "缺少顶部结构化 YAML Frontmatter（`--- ... ---`）。",
            "按 references/mission-template.md 顶部格式补全结构化字段，或让 Codex 将你的自然语言需求转为标准任务书草稿后再校验。",
        )

    # 1. Placeholder residue check (frontmatter + non-quote body)
    for k, v in meta.items():
        val_str = ", ".join(v) if isinstance(v, list) else str(v)
        ph = _find_placeholders(val_str)
        if ph:
            add_red(
                "frontmatter.{}".format(k),
                "字段 `{}` 仍包含未替换占位符: {}".format(k, ", ".join(ph)),
                "请将 `{}` 替换为该课题的真实值。".format(k),
            )

    body_non_quote = "\n".join(
        ln for ln in (body or "").splitlines() if not ln.lstrip().startswith(">")
    )
    body_ph = _find_placeholders(body_non_quote)
    if body_ph:
        add_red(
            "body.placeholders",
            "任务书正文仍残留未替换占位符: {}".format(", ".join(body_ph[:8])),
            "请替换或删除所有 `<...>`、`TBD`/`TODO` 占位符后再落盘。",
        )

    # 2. NAS persistence & runtime environment fields
    project_dir = str(meta.get("project_dir") or "").strip()
    repo_dir = str(meta.get("repo_dir") or "").strip()
    dataset_nas_path = str(meta.get("dataset_nas_path") or "").strip()
    conda_env = str(meta.get("conda_env") or "").strip()
    run_cmd_template = str(meta.get("run_cmd_template") or "").strip()

    for pname, pval in (("project_dir", project_dir), ("repo_dir", repo_dir)):
        if not pval:
            add_red(
                pname,
                "缺少必填 NAS 路径 `{}`。".format(pname),
                "填写 NAS 绝对路径，例如 `/mnt/nas/projects/<你的课题名>{}`。".format(
                    "/repo" if pname == "repo_dir" else ""
                ),
            )
        elif not pval.startswith("/"):
            add_red(
                pname,
                "`{}` 不是绝对路径: `{}`。".format(pname, pval),
                "改为 NAS 绝对路径（以 `/mnt/nas/...` 开头）。",
            )
        elif _is_forbidden_local_path(pval):
            add_red(
                pname,
                "`{}` 指向本地 Mac 或临时目录 (`{}`)，违反 100% NAS 持久化红线！".format(pname, pval),
                "请改为 NAS 路径（例如 `/mnt/nas/projects/...`），切勿落盘在 Mac 本机。",
            )
        elif "nas" not in pval.lower():
            add_yellow(
                pname,
                "`{}` (`{}`) 路径中未包含 `nas`，请确认其确实位于共享 NAS 挂载点。".format(pname, pval),
                "默认控制节点 `gpu-ctrl` 的 NAS 根目录为 `/mnt/nas`。",
            )

    if not dataset_nas_path:
        add_red(
            "dataset_nas_path",
            "缺少 `dataset_nas_path`（数据集 NAS 路径）。",
            "填写真实 NAS 数据集路径（如 `/mnt/nas/datasets/...`）；若为纯合成数据课题可显式填 `synthetic` 或 `none`。",
        )
    elif dataset_nas_path.lower() not in SYNTHETIC_DATA_MARKERS:
        if not dataset_nas_path.startswith("/"):
            add_red(
                "dataset_nas_path",
                "`dataset_nas_path` 不是绝对路径: `{}`。".format(dataset_nas_path),
                "请填写 NAS 绝对路径，或若是合成数据则填 `synthetic`。",
            )
        elif _is_forbidden_local_path(dataset_nas_path):
            add_red(
                "dataset_nas_path",
                "`dataset_nas_path` 指向 Mac/临时路径 (`{}`)，违反零 Mac 落盘原则！".format(dataset_nas_path),
                "请改为 NAS 数据集路径（`/mnt/nas/datasets/...`）。",
            )

    if not conda_env:
        add_red(
            "conda_env",
            "缺少远端运行环境 `conda_env`。",
            "填写 `gpu-ctrl`/集群上的 Conda 环境名（如 `base`、`torch2`；无需切换环境可填 `system`）。",
        )
    if not run_cmd_template:
        add_red(
            "run_cmd_template",
            "缺少训练/评测启动命令模板 `run_cmd_template`。",
            '例如: `python train.py --data-dir "$RGO_DATA_DIR" --out-dir "$RGO_JOB_DIR"`。',
        )

    # 3. Core scientific goal & anti-cheating eval contract
    venue = str(meta.get("venue") or "").strip()
    primary_metric = str(meta.get("primary_metric") or "").strip()
    direction = str(meta.get("direction") or "").strip().lower()
    eval_files = _as_str_list(meta.get("eval_files"))
    secondary_metrics = _as_str_list(meta.get("secondary_metrics"))

    if not venue:
        add_red("venue", "缺少目标会议 `venue`。", "例如 `CVPR`、`NeurIPS`、`ICLR`、`ICML`、`ICCV`、`ECCV` 或 `TPAMI`。")
    if not primary_metric:
        add_red("primary_metric", "缺少核心主指标 `primary_metric`。", "例如 `val_acc`、`mAP`、`val_loss`、`FID`。")
    if direction not in ("maximize", "minimize"):
        add_red(
            "direction",
            "主指标方向 `direction` 无效或缺失 (`{}`) 。".format(direction or "空"),
            "必须显式设为 `maximize` 或 `minimize`。",
        )
    if not eval_files:
        add_red(
            "eval_files",
            "缺少必须锁死 SHA256 的只读评测/划分文件 `eval_files`（防作弊红线）。",
            "请列出评测脚本与数据划分文件路径，如 `[eval.py, data/splits.json]`。",
        )

    # 4. Five Mandatory Launch Confirmations
    max_gpus, gpus_ok = _parse_optional_int(meta.get("max_gpus"))
    if not gpus_ok or max_gpus is None or max_gpus <= 0:
        add_red(
            "max_gpus",
            "`max_gpus` 缺失或不是正整数 (`{}`)。".format(meta.get("max_gpus", "")),
            "必须由用户显式指定最大并发卡数，如 `max_gpus: 2`。",
        )

    max_hours, hours_ok = _parse_optional_float(meta.get("max_hours"))
    max_waves, waves_ok = _parse_optional_int(meta.get("max_waves"))
    if not hours_ok:
        add_red("max_hours", "`max_hours` 不是合法数字 (`{}`)。".format(meta.get("max_hours")), "填正数小时数（如 `12`）或留空 `null`。")
    if not waves_ok:
        add_red("max_waves", "`max_waves` 不是合法整数 (`{}`)。".format(meta.get("max_waves")), "填正整数波次（如 `6`）或留空 `null`。")
    has_hours = max_hours is not None and max_hours > 0.0
    has_waves = max_waves is not None and max_waves > 0
    if not has_hours and not has_waves:
        add_red(
            "max_hours / max_waves",
            "未指定运行预算：`max_hours` 与 `max_waves` 至少需显式填写一项正值。",
            "例如设置 `max_hours: 12` 或 `max_waves: 6`（另一项可留 `null`）。",
        )

    github_repo = str(meta.get("github_repo") or "").strip()
    if not github_repo:
        add_red(
            "github_repo",
            "缺少目标 GitHub 仓库 `github_repo`。",
            "请填具体 `owner/repo` 或仓库 URL；若暂不同步到 GitHub，请显式写 `none`。",
        )
    elif github_repo.lower() not in ("none", "local", "local-only"):
        slug = _normalize_gh_slug(github_repo)
        if "/" not in slug or len(slug.split("/")) < 2:
            add_red(
                "github_repo",
                "`github_repo` 格式无效 (`{}`)。".format(github_repo),
                "应为 `owner/repo`、完整 GitHub URL，或显式 `none`。",
            )

    profile = str(meta.get("profile") or "").strip().lower()
    reasoning_effort = str(meta.get("reasoning_effort") or "").strip().lower()
    if profile and reasoning_effort:
        add_red(
            "profile / reasoning_effort",
            "`profile` (`{}`) 与 `reasoning_effort` (`{}`) 互斥，不能同时设置。".format(profile, reasoning_effort),
            "推荐使用 4 档动态推理（保留 `profile` 并置空 `reasoning_effort: \"\"`）；若需固定单档则置空 `profile: \"\"`。",
        )
    elif not profile and not reasoning_effort:
        add_red(
            "profile",
            "未指定推理算力档位（`profile` 与 `reasoning_effort` 均为空）。",
            "请从四档中显式指定一项：`economy`（省钱档）、`balanced`（均衡档）、`research-max`（Max）或 `research-ultra`（Ultra）。",
        )
    elif profile and profile not in VALID_PROFILES:
        add_red(
            "profile",
            "`profile` 取值非法 (`{}`)。".format(profile),
            "合法取值为 `economy`、`balanced`、`research-max` 或 `research-ultra`。",
        )
    elif reasoning_effort and reasoning_effort not in VALID_EFFORTS:
        add_red(
            "reasoning_effort",
            "`reasoning_effort` 取值非法 (`{}`)。".format(reasoning_effort),
            "合法取值为 `low`、`medium`、`high`、`xhigh`、`ultra` 或 `max`。",
        )

    for sf, smsg, ssug in policy.validate_scheduling_meta(meta, max_gpus=max_gpus):
        add_red(sf, smsg, ssug)

    # 4b. Paper Benchmark Validation Suites (Stage-B public suites vs. Stage-C one-shot blind suites)
    stage_b_suites = policy.parse_suite_entries(meta.get("stage_b_suites"))
    stage_c_suites = policy.parse_suite_entries(meta.get("stage_c_blind_suites"))
    dev_cf = {d.strip().casefold() for d in _as_str_list(meta.get("development_domains"))}
    used_dev_cf = {d.strip().casefold() for d in _as_str_list((spec or {}).get("used_development_domains"))}
    conf_cf = {d.strip().casefold() for d in _as_str_list(meta.get("confirmation_domains"))}

    seen_b = set()
    seen_c = set()
    for field_name, suites_list, seen_set in (
        ("stage_b_suites", stage_b_suites, seen_b),
        ("stage_c_blind_suites", stage_c_suites, seen_c),
    ):
        for entry in suites_list:
            sname = entry["name"]
            spath = entry["path"]
            scf = sname.casefold()
            if not sname:
                add_red(
                    "frontmatter.{}".format(field_name),
                    "`{}` 存在空套件名称条目: `{}`。".format(field_name, entry["raw"]),
                    "请使用格式 `name | /abs/nas/path | description`。",
                )
                continue
            if scf in seen_set:
                add_red(
                    "frontmatter.{}".format(field_name),
                    "`{}` 中存在重复套件名称 `{}`。".format(field_name, sname),
                    "请去重或为不同套件指定唯一名称。",
                )
            seen_set.add(scf)
            if spath and spath.lower() not in ("in-repo", "none"):
                if _is_forbidden_local_path(spath):
                    add_red(
                        "frontmatter.{}".format(field_name),
                        "`{}` 套件 `{}` 指向本地 Mac 或临时目录 (`{}`)，违反 100% NAS 持久化红线！".format(
                            field_name, sname, spath
                        ),
                        "请改为共享 NAS 绝对路径（如 `/mnt/nas/...`）。",
                    )
                elif not spath.startswith("/"):
                    add_red(
                        "frontmatter.{}".format(field_name),
                        "`{}` 套件 `{}` 路径不是绝对路径: `{}`。".format(field_name, sname, spath),
                        "请填写 NAS 绝对路径，或若是仓内脚本则填 `in-repo`。",
                    )

    bc_overlap = sorted(seen_b & seen_c)
    if bc_overlap:
        add_red(
            "stage_c_blind_suites",
            "`stage_b_suites` 与 `stage_c_blind_suites` 存在重叠套件: {}（会破坏盲测隔离！）。".format(", ".join(bc_overlap)),
            "同一基准只能属于 Stage-B 或 Stage-C 其中之一，请移除重叠项。",
        )
    c_dev_overlap = sorted(seen_c & (dev_cf | used_dev_cf))
    if c_dev_overlap:
        add_red(
            "stage_c_blind_suites",
            "`stage_c_blind_suites` 与已用开发域重叠: {}（已开发数据不可再标作盲测！）。".format(", ".join(c_dev_overlap)),
            "请将其移至 `stage_b_suites` 或替换为真正未接触过的全新盲测基准。",
        )
    b_conf_overlap = sorted(seen_b & conf_cf)
    if b_conf_overlap:
        add_red(
            "stage_b_suites",
            "`stage_b_suites` 与 `confirmation_domains` 重叠: {}（确认域仅限 Stage-C 一次性盲测！）。".format(", ".join(b_conf_overlap)),
            "请将其移至 `stage_c_blind_suites` 或从 `confirmation_domains` 移除。",
        )

    # Check contradiction between external suite paths and blanket body bans
    proj_norm = project_dir.rstrip("/")
    external_suites = [
        e["name"]
        for e in (stage_b_suites + stage_c_suites)
        if e["path"].startswith("/")
        and proj_norm
        and not (e["path"] == proj_norm or e["path"].startswith(proj_norm + "/"))
    ]
    if external_suites:
        ban_re = re.compile(
            r"(禁止读取其他项目|不得读取其他项目|Never read other research projects|未授权.*使用新数据)",
            re.IGNORECASE,
        )
        exempt_re = re.compile(
            r"(stage_b_suites|stage_c_blind_suites|除.*授权|except.*authorized|豁免)",
            re.IGNORECASE,
        )
        if ban_re.search(body_non_quote) and not exempt_re.search(body_non_quote):
            add_red(
                "consistency.suite_boundary",
                "任务书声明了项目外 NAS 验收套件 {}，但正文含「禁止读取其他项目/未授权使用新数据」一刀切禁令且未写明豁免条款！".format(
                    external_suites
                ),
                "请在正文第 5 节显式写明豁免：除任务书 `stage_b_suites` / `stage_c_blind_suites` 明确授权的只读路径外，禁止读取其他项目或回喂调参。",
            )

    # 5. Body semantic checks (Scientific problem, Stage-A/B, Yellow CCF-A quality checks)
    sections = _extract_markdown_sections(body)
    problem_sec = _find_section_text(sections, ("论文定位", "科学问题", "痛点", "problem", "objective"))
    stage_sec = _find_section_text(sections, ("stage-a", "stage-b", "小规模", "全量", "口径", "protocol"))
    boundary_sec = _find_section_text(sections, ("可修改", "边界", "禁区", "constraint", "boundary"))
    history_sec = _find_section_text(sections, ("已有进展", "避坑", "history", "prior", "pitfall"))

    if not problem_sec or "现有 SOTA 在什么场景/切片下存在什么本质缺陷？" in problem_sec or len(problem_sec) < 25:
        add_red(
            "body.scientific_problem",
            "缺少实质性的「核心科学问题 / 痛点描述」（或仍为模板原始问句）。",
            "请用 3–5 句话写清现有 SOTA 的核心瓶颈与期望提出的原则性方法方向。",
        )

    stage_low = stage_sec.lower()
    has_stage_a = ("stage-a" in stage_low) or ("stage a" in stage_low) or ("小规模" in stage_sec)
    has_stage_b = ("stage-b" in stage_low) or ("stage b" in stage_low) or ("全量" in stage_sec)
    if not stage_sec or not has_stage_a or not has_stage_b:
        add_red(
            "body.stage_a_b",
            "正文缺少完整的 Stage-A（小规模验证）或 Stage-B（全量实验）口径定义。",
            "请分别写清 Stage-A 如何缩宽度验证以及 Stage-B 的全量数据集/骨干/基线标准。",
        )
    else:
        # 3A: Strong Yellow warning (NOT hard blocker) if Stage-A appears to truncate epochs
        stage_a_part = stage_sec
        m_split = re.search(r"stage[\s-]*b|全量标准", stage_sec, re.IGNORECASE)
        if m_split:
            stage_a_part = stage_sec[: m_split.start()]
        if has_affirmative_short_epoch(stage_a_part):
            add_yellow(
                "body.stage_a_epochs",
                "Stage-A 口径中检测到疑似短 Epoch / 提前截断表述，可能扼杀顿悟（grokking）或延迟相变。",
                "若本课题属于 LoRA/VLM 微调等天然短 Epoch 收敛任务，确认后可直接放行；若是从头训练或可能存在延迟涌现的算法研究，建议改为缩小问题宽度（分层子集/轻量骨干）并保留完整收敛周期。",
            )
        stage_b_part = stage_sec[m_split.start() :] if m_split else stage_sec
        if not re.search(r"(seed|种子|mean\s*[±+/-]\s*std|消融|ablation)", stage_b_part, re.IGNORECASE):
            add_yellow(
                "body.stage_b_rigor",
                "Stage-B 口径未提及多 Seed（如 3 seeds 报 mean ± std）或消融实验要求。",
                "CCF-A 顶会通常要求全量结果带多 Seed 方差与核心消融，建议在 Stage-B 中补明。",
            )

    # Yellow scientific quality checks
    if not secondary_metrics:
        add_yellow(
            "secondary_metrics",
            "未填写副指标 / 诊断切片（`secondary_metrics`）。",
            "强烈建议补 2–4 个切片或副指标（如 `tail_acc`、`ood_acc`、`ece`、`small_ap`、`peak_vram_gb`），以启用 Per-Slice Champions 跨分支综合与 Serendipity 保护。",
        )

    combined_boundary = (problem_sec + "\n" + boundary_sec).lower()
    if not any(
        tok in combined_boundary
        for tok in ("禁", "不接受", "边界", "forbid", "do not", "latency", "vram", "显存", "延迟", "伪创新")
    ):
        add_yellow(
            "body.boundaries",
            "未明确「不接受的伪创新」或「禁止触碰/资源上限边界」。",
            "建议写明禁区（如禁靠换大骨干/外部数据刷点、推理延迟/显存上限、禁止修改的模块）。",
        )

    if not stage_b_suites:
        single_only = bool(
            re.search(
                r"(仅主数据集|仅源域|无额外外部主表|single dataset only|no external benchmark)",
                stage_sec,
                re.IGNORECASE,
            )
        )
        if not single_only:
            add_yellow(
                "stage_b_suites",
                "未配置 `stage_b_suites`（论文主表 / 系统消融 / 跨基准验收套件）。",
                "若你的 CCF-A 论文需要自动跑完整外域主表、跨基准表或消融表，请显式列出 `stage_b_suites`（格式 `name | /abs/nas/path | desc`），否则 Agent 不会自行访问未授权基准；若确实仅主数据集，请在 Stage-B 口径中写明「仅主数据集」。",
            )
    elif (
        "graduation_min_signals" not in meta
        and not re.search(r"(毕业|graduation|晋升)", body_non_quote, re.IGNORECASE)
    ):
        add_yellow(
            "graduation_policy",
            "已配置 `stage_b_suites`，但未显式说明候选毕业晋升判据。",
            "将默认启用 `graduation_min_signals=2`、`graduation_require_nonnegative_primary=true`、`max_stage_b_per_lineage=1`、`max_stage_b_candidates=4`；如需自定义请在顶部 frontmatter 覆盖。",
        )

    if str(meta.get("research_mode") or "") == "aggressive" and not _as_str_list(meta.get("confirmation_domains")) and not stage_c_suites:
        add_yellow(
            "stage_c_blind_suites",
            "`aggressive` 模式下未配置 `confirmation_domains` 与 `stage_c_blind_suites`。",
            "本次任务将仅产出开发域与 Stage-B 验证结果，不会触发 Stage-C 一次性盲测确认；如需终测请显式声明。",
        )

    if history_sec:
        h_stripped = history_sec.replace("Stage-A = ...", "").replace("Stage-B = ...", "").replace("run_...", "")
        mentions_prior = bool(re.search(r"(0\.\d+|\d+\.\d+%?|baseline|已有|之前)", h_stripped, re.IGNORECASE))
        mentions_pitfall = bool(re.search(r"(无效|失败|死路|踩坑|避坑|过拟合|崩|不涨|退化|fail|dead end|pitfall)", h_stripped, re.IGNORECASE))
        if mentions_prior and not mentions_pitfall:
            add_yellow(
                "body.pitfalls",
                "检测到老课题已有 Baseline 进展，但未记录「已试过无效的死路/避坑点」。",
                "建议补 1–3 条已证伪方向，避免 Codex 重复探索走过的弯路。",
            )

    # 6. Cross-check consistency with spec.json & daemon launch args
    if spec:
        sp_metric = str(spec.get("primary_metric") or "").strip()
        sp_dir = str(spec.get("direction") or "").strip().lower()
        if primary_metric and sp_metric and primary_metric != sp_metric:
            add_red(
                "consistency.primary_metric",
                "任务书 `primary_metric='{}'` 与 `spec.json` (`'{}'`) 不一致！".format(primary_metric, sp_metric),
                "请统一任务书与 `spec.json` 的主指标口径。",
            )
        if direction and sp_dir and direction != sp_dir:
            add_red(
                "consistency.direction",
                "任务书 `direction='{}'` 与 `spec.json` (`'{}'`) 不一致！".format(direction, sp_dir),
                "请统一任务书与 `spec.json` 的优化方向。",
            )

    if daemon_args is not None:
        d_gpus = getattr(daemon_args, "max_gpus", None)
        if d_gpus is not None and max_gpus is not None and int(d_gpus) > 0:
            if int(d_gpus) > int(max_gpus):
                add_red(
                    "consistency.max_gpus",
                    "启动参数 `--max-gpus {}` 超过任务书声明的上限 `max_gpus: {}`！".format(d_gpus, max_gpus),
                    "请调小 `--max-gpus` 或先与用户确认并更新任务书的 `max_gpus`。",
                )
            elif int(d_gpus) < int(max_gpus):
                add_yellow(
                    "consistency.max_gpus",
                    "本次启动 `--max-gpus {}` 低于任务书上限 `{}`（按更严格的命令行限额执行）。".format(d_gpus, max_gpus),
                    "如属有意缩卡可忽略。",
                )

        if bool(getattr(daemon_args, "sync_github", False)):
            d_gh = (getattr(daemon_args, "github_repo", "") or (spec or {}).get("github_repo") or "").strip()
            if github_repo.lower() in ("none", "local", "local-only"):
                add_red(
                    "consistency.github_repo",
                    "任务书 `github_repo` 为 `{}`（显式不同步），但启动时开启了 `--sync-github`！".format(github_repo),
                    "请去掉 `--sync-github`，或先与用户确认目标 GitHub 仓库并更新任务书。",
                )
            elif d_gh and github_repo and _normalize_gh_slug(d_gh) != _normalize_gh_slug(github_repo):
                add_red(
                    "consistency.github_repo",
                    "启动目标仓库 `{}` 与任务书 `github_repo: {}` 不一致！".format(d_gh, github_repo),
                    "请核对后保持一致，防止推错 GitHub 仓库。",
                )

        d_prof = (getattr(daemon_args, "profile", None) or "").strip().lower()
        d_eff = (getattr(daemon_args, "reasoning_effort", None) or "").strip().lower()
        if profile and d_prof and d_prof != profile:
            add_yellow(
                "consistency.profile",
                "本次启动 `--profile {}` 与任务书默认档位 `{}` 不同（将按本次命令行档位运行）。".format(d_prof, profile),
                "若长期切换档位，建议顺手同步更新任务书 `profile`。",
            )
        elif profile and d_eff and not d_prof:
            add_yellow(
                "consistency.profile",
                "本次启动使用固定 `--reasoning-effort {}` 覆盖任务书的 `--profile {}`。".format(d_eff, profile),
                "如属本次临时覆写可忽略。",
            )

    # 7. Live NAS Pre-Flight Checks (2A: runs automatically unless --offline)
    if not offline and bridge is not None:
        if repo_dir and repo_dir.startswith("/") and not _is_forbidden_local_path(repo_dir):
            repo_exists = bridge.exists(repo_dir)
            preflight.append({"check": "repo_dir", "path": repo_dir, "exists": repo_exists})
            if not repo_exists:
                add_yellow(
                    "preflight.repo_dir",
                    "NAS 实机预检：代码仓目录 `{}` 尚未存在。".format(repo_dir),
                    "请先在 NAS (`gpu-ctrl`) 上创建或克隆代码仓后再启动正式实验。",
                )
            else:
                for ef in eval_files:
                    ef_path = ef if ef.startswith("/") else posixpath.join(repo_dir, ef)
                    ef_ok = bridge.isfile(ef_path)
                    preflight.append({"check": "eval_file", "path": ef_path, "exists": ef_ok})
                    if not ef_ok:
                        add_red(
                            "preflight.eval_files",
                            "NAS 实机预检：锁定的评测文件 `{}` 在 `{}` 中不存在！".format(ef, repo_dir),
                            "请核对 `eval_files` 相对路径拼写，或在代码仓中确认该评测/划分文件位置。",
                        )

        if (
            dataset_nas_path
            and dataset_nas_path.lower() not in SYNTHETIC_DATA_MARKERS
            and dataset_nas_path.startswith("/")
            and not _is_forbidden_local_path(dataset_nas_path)
        ):
            ds_exists = bridge.exists(dataset_nas_path)
            preflight.append({"check": "dataset_nas_path", "path": dataset_nas_path, "exists": ds_exists})
            if not ds_exists:
                add_yellow(
                    "preflight.dataset_nas_path",
                    "NAS 实机预检：数据集路径 `{}` 尚未存在。".format(dataset_nas_path),
                    "请确认路径拼写无误，或在首波实验前将数据集落到该 NAS 路径。",
                )

        for field_name, suites_list in (
            ("stage_b_suites", stage_b_suites),
            ("stage_c_blind_suites", stage_c_suites),
        ):
            for entry in suites_list:
                sp = entry["path"]
                if sp and sp.startswith("/") and not _is_forbidden_local_path(sp):
                    sp_exists = bridge.exists(sp)
                    preflight.append({"check": field_name, "name": entry["name"], "path": sp, "exists": sp_exists})
                    if not sp_exists:
                        add_yellow(
                            "preflight.{}".format(field_name),
                            "NAS 实机预检：`{}` 套件 `{}` 路径 `{}` 尚未存在。".format(field_name, entry["name"], sp),
                            "请核对路径拼写，或在进入 Stage-B/C 前确认该只读 NAS 目录已挂载。",
                        )

        if conda_env and conda_env.lower() not in ("base", "system", "none"):
            env_res = bridge.run_shell(
                "if [ -d \"$HOME/miniconda3/envs/\"{e} ] || [ -d \"/data/$USER/miniconda3/envs/\"{e} ] || "
                "(command -v conda >/dev/null 2>&1 && conda env list 2>/dev/null | awk '{{print $1}}' | grep -Fxq {q}); "
                "then echo FOUND; else echo MISSING; fi".format(
                    e=shlex.quote(conda_env), q=shlex.quote(conda_env)
                ),
                timeout=20,
            )
            env_found = env_res.returncode == 0 and "FOUND" in (env_res.stdout or "")
            preflight.append({"check": "conda_env", "env": conda_env, "exists": env_found})
            if not env_found:
                add_yellow(
                    "preflight.conda_env",
                    "实机预检：在当前控制节点未检测到名为 `{}` 的 Conda 环境。".format(conda_env),
                    "请确认环境名拼写，或在执行机上提前建好该环境（也可在 `gpu-ctrl` 用 `conda env list` 核对）。",
                )

    sched_cfg = policy.resolve_scheduling_config(spec=spec, daemon_args=daemon_args, meta=meta)
    launch_config_table = policy.format_launch_config_table(
        spec=spec, sched_cfg=sched_cfg, daemon_args=daemon_args, meta=meta
    )
    ok = (len(red) == 0) and ((not strict) or (len(yellow) == 0))
    status = "FAIL" if not ok else ("PASS_WITH_WARNINGS" if yellow else "PASS")
    parsed_summary = {
        "control_server": str(meta.get("control_server") or "gpu-ctrl").strip(),
        "project_dir": project_dir,
        "repo_dir": repo_dir,
        "dataset_nas_path": dataset_nas_path,
        "conda_env": conda_env,
        "venue": venue,
        "primary_metric": primary_metric,
        "direction": direction,
        "secondary_metrics": secondary_metrics,
        "eval_files": eval_files,
        "max_gpus": max_gpus,
        "max_hours": max_hours,
        "max_waves": max_waves,
        "github_repo": github_repo,
        "research_mode": meta.get("research_mode"),
        "profile": profile,
        "reasoning_effort": reasoning_effort,
        "model": str(meta.get("model") if "model" in meta else "gpt-6.3-astra").strip(),
        "service_tier": str(meta.get("service_tier") if "service_tier" in meta else "").strip(),
        "stage_b_suites": [e["raw"] for e in stage_b_suites],
        "stage_c_blind_suites": [e["raw"] for e in stage_c_suites],
        "scheduling": sched_cfg,
    }
    return {
        "ok": ok,
        "status": status,
        "strict": strict,
        "offline": offline or (bridge is None),
        "red_count": len(red),
        "yellow_count": len(yellow),
        "red": red,
        "yellow": yellow,
        "preflight": preflight,
        "parsed": parsed_summary,
        "launch_config_table": launch_config_table,
    }


def format_mission_report(result: Dict[str, Any]) -> str:
    """Format human-readable Chinese/English Mission Charter validation report."""
    lines = [
        "=== CCF-A Mission Charter Validation ===",
        "Status: {} | Mode: {} | Red Blockers: {} | Yellow Warnings: {}".format(
            result["status"],
            "offline" if result["offline"] else "live-nas-preflight",
            result["red_count"],
            result["yellow_count"],
        ),
    ]
    if result["red"]:
        lines.append("")
        lines.append("🔴 红灯必改项（必须修正/补全后才能落盘或启动）：")
        for idx, item in enumerate(result["red"], 1):
            lines.append("  {}. [{}] {}".format(idx, item["field"], item["message"]))
            lines.append("     -> 修改建议: {}".format(item["suggestion"]))
    if result["yellow"]:
        lines.append("")
        lines.append("🟡 黄灯科研/预检建议（不阻断，但强烈建议补全或与用户确认）：")
        for idx, item in enumerate(result["yellow"], 1):
            lines.append("  {}. [{}] {}".format(idx, item["field"], item["message"]))
            lines.append("     -> 补全建议: {}".format(item["suggestion"]))
    if result["ok"]:
        p = result["parsed"]
        lines.append("")
        lines.append("✅ 已解析核心契约：")
        lines.append(
            "  - Project: {} | Repo: {} | Venue: {}".format(
                p["project_dir"], p["repo_dir"], p["venue"]
            )
        )
        lines.append(
            "  - Metric: {} ({}) | Eval Locks: {}".format(
                p["primary_metric"], p["direction"], ", ".join(p["eval_files"])
            )
        )
        budget_parts = []  # type: List[str]
        if p["max_hours"]:
            budget_parts.append("--max-hours {}".format(p["max_hours"]))
        if p["max_waves"]:
            budget_parts.append("--max-waves {}".format(p["max_waves"]))
        tier_flag = (
            "--profile {}".format(p["profile"])
            if p["profile"]
            else "--reasoning-effort {}".format(p["reasoning_effort"])
        )
        gh_flag = (
            "--github-repo {} --sync-github".format(shlex.quote(p["github_repo"]))
            if p["github_repo"].lower() not in ("none", "local", "local-only")
            else "(sync-off)"
        )
        lines.append(
            "  - Launch Gate: --max-gpus {} | {} | {} | {}".format(
                p["max_gpus"], " ".join(budget_parts), tier_flag, gh_flag
            )
        )
    if result.get("launch_config_table"):
        lines.append("")
        lines.append(result["launch_config_table"])
    return "\n".join(lines)


def cmd_validate_mission(args: argparse.Namespace) -> int:
    """Validate a Mission Charter draft (stdin/local/NAS) and optionally atomically write it to NAS on PASS."""
    bridge = None  # type: Optional[NASBridge]
    mission_text = ""

    if args.mission_file == "-":
        mission_text = sys.stdin.read()
    elif args.mission_file:
        if os.path.isfile(args.mission_file):
            with open(args.mission_file, "r", encoding="utf-8") as fh:
                mission_text = fh.read()
        elif args.project_dir:
            bridge = NASBridge(
                args.project_dir,
                server=args.server,
                config_path=args.config,
                force_local=args.local,
            )
            mission_text = bridge.read_text(args.mission_file)
        else:
            print("ERROR: mission file not found: {}".format(args.mission_file), file=sys.stderr)
            return 2
    elif args.project_dir:
        bridge = NASBridge(
            args.project_dir,
            server=args.server,
            config_path=args.config,
            force_local=args.local,
        )
        paths = ar_paths(bridge)
        if not bridge.isfile(paths["mission"]):
            print(
                "ERROR: Mission Charter not found on NAS at {}. Draft and validate one using references/mission-template.md first.".format(
                    paths["mission"]
                ),
                file=sys.stderr,
            )
            return 2
        mission_text = bridge.read_text(paths["mission"])
    else:
        print(
            "ERROR: Specify --mission-file <path|-> and/or --project-dir <nas_project_dir>.",
            file=sys.stderr,
        )
        return 2

    # Establish NAS bridge for live pre-flight or --write-to-nas if needed
    _, preview_meta, _, _ = parse_mission_frontmatter(mission_text)
    effective_proj = (args.project_dir or str(preview_meta.get("project_dir") or "")).strip()
    if (not args.offline or args.write_to_nas) and bridge is None and effective_proj:
        if effective_proj.startswith("/") and not _is_forbidden_local_path(effective_proj):
            bridge = NASBridge(
                effective_proj,
                server=args.server,
                config_path=args.config,
                force_local=args.local,
            )

    spec = None  # type: Optional[Dict[str, Any]]
    if bridge is not None and not args.offline:
        paths = ar_paths(bridge)
        if bridge.isfile(paths["spec"]):
            try:
                spec = bridge.read_json(paths["spec"])
            except Exception:
                spec = None

    result = validate_mission_text(
        mission_text,
        bridge=bridge,
        offline=args.offline,
        strict=args.strict,
        spec=spec,
    )

    if args.write_to_nas:
        if args.offline or getattr(args,"research_mode", None) not in policy.MODES or args.research_mode != preview_meta.get("research_mode"):
            print("Live validation and matching user-confirmed --research-mode required for writes", file=sys.stderr)
            return 2
        if not result["ok"]:
            result["written_to_nas"] = False
            if args.format == "json":
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print(format_mission_report(result))
                print("\nBLOCKED: 任务书未通过校验，拒绝写入 NAS！请先修正上述红灯项。", file=sys.stderr)
            return 2
        if bridge is None:
            print("ERROR: --write-to-nas requires a valid NAS --project-dir (or project_dir in frontmatter).", file=sys.stderr)
            return 2
        paths = ar_paths(bridge)
        bridge.mkdir_p(paths["root"])
        bridge.write_text_atomic(paths["mission"], mission_text.rstrip() + "\n")
        result["written_to_nas"] = True
        result["nas_mission_path"] = paths["mission"]

    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_mission_report(result))
        if result.get("written_to_nas"):
            print("\n✅ 已原子落盘至 NAS: {}".format(result["nas_mission_path"]))
    return 0 if result["ok"] else 2


def cmd_hitl(args: argparse.Namespace) -> int:
    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    action = args.action
    if action == "list":
        data = load_human_directives(bridge, paths)
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    if action == "cancel":
        if not args.directive_id:
            print("ERROR: --directive-id is required for hitl cancel.", file=sys.stderr)
            return 2
        try:
            rec = update_human_directive_status(bridge, paths, args.directive_id, "cancelled")
        except ValueError as exc:
            print("ERROR: {}".format(exc), file=sys.stderr)
            return 2
        print(json.dumps(rec, indent=2, ensure_ascii=False))
        return 0
    if action == "add":
        spec = bridge.read_json(paths["spec"])
        tree = bridge.read_json(paths["tree"])
        try:
            rec = add_human_directive(
                bridge=bridge,
                paths=paths,
                spec=spec,
                tree=tree,
                action=args.directive_action,
                text=args.text,
                node_id=args.node_id,
                priority=args.priority,
                sticky=bool(args.sticky),
            )
        except ValueError as exc:
            print("ERROR: {}".format(exc), file=sys.stderr)
            return 2
        print(json.dumps(rec, indent=2, ensure_ascii=False))
        return 0
    print("ERROR: Unknown hitl action '{}'".format(action), file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="NAS-persisted CCF-A autoresearch state machine & anti-false-negative hard gates."
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--project-dir", required=True, help="NAS project directory")
        sp.add_argument("--server", help="Specific SSH server from cluster.json")
        sp.add_argument("--config", help="Optional path to cluster.json")
        sp.add_argument(
            "--local",
            action="store_true",
            help="Force direct local POSIX access (for remote Linux host or unit tests)",
        )

    sp_init = sub.add_parser("init", help="Initialize NAS .autoresearch contract & tree")
    add_common(sp_init)
    sp_init.add_argument("--research-mode", choices=policy.MODES, required=True)
    switch = sub.add_parser("switch-mode", help="Apply an explicitly approved charter at a paused wave boundary")
    add_common(switch)
    switch.add_argument("--research-mode", choices=policy.MODES, required=True)
    switch.add_argument("--mission-file", required=True)
    switch.add_argument("--after-wave", type=int, required=True)
    switch.add_argument("--dry-run",action="store_true")
    switch.set_defaults(func=cmd_switch_mode)
    for stage in ("e","c"):
        gate = sub.add_parser("check-stage-"+stage)
        add_common(gate)
        gate.add_argument("--node-id", required=True)
        gate.add_argument("--domains", required=True, help="comma-separated approved domains")
        gate.set_defaults(func=cmd_check_scope)
    sp_init.add_argument("--repo-dir", help="NAS git repo path (default: <project-dir>/repo)")
    sp_init.add_argument("--title", required=True)
    sp_init.add_argument("--venue", default="CVPR/NeurIPS/ICLR")
    sp_init.add_argument("--domain", default="CV / Multimodal / ML")
    sp_init.add_argument("--primary-metric", default="val_acc")
    sp_init.add_argument("--direction", choices=["maximize", "minimize"], default="maximize")
    sp_init.add_argument("--secondary-metrics", default="")
    sp_init.add_argument("--stage-a-min-gain", type=float, default=0.005)
    sp_init.add_argument("--stage-a-max-primary-drop", type=float, default=0.005)
    sp_init.add_argument("--eval-files", default="", help="Comma-separated eval/split files to SHA256 lock")
    sp_init.add_argument("--github-repo", default="", help="User-confirmed GitHub target repo (owner/repo, URL, or 'none')")
    sp_init.add_argument("--tracking-branch", default="research/log")
    sp_init.add_argument("--force", action="store_true", help="Overwrite existing tree.json/spec.json if project was already initialized")
    sp_init.set_defaults(func=cmd_init)

    sp_ve = sub.add_parser("verify-eval", help="Verify locked eval/split file SHA256 hashes")
    add_common(sp_ve)
    sp_ve.set_defaults(func=cmd_verify_eval)

    sp_sum = sub.add_parser("summary", help="Print compact state summary + Per-Slice Champions + Lazy Reserve Pool")
    add_common(sp_sum)
    sp_sum.add_argument("--show-reserve", action="store_true", help="Force-expand Reserve Pool even while active frontier has work")
    sp_sum.set_defaults(func=cmd_summary)

    sp_add = sub.add_parser("add-node", help="Pre-register a hypothesis node (enforces Stage-B gate & Tier-3 quota)")
    add_common(sp_add)
    sp_add.add_argument("--node-id", required=True)
    sp_add.add_argument("--plan-id", default="", help="ID from the active advisory queue")
    sp_add.add_argument("--config-json",default="",help="Canonical experiment settings including seeds")
    sp_add.add_argument("--repeat-reason",default="",help="Reason for a declared replication")
    sp_add.add_argument("--method-family", default="")
    sp_add.add_argument("--exploration-track", choices=["new_mechanism","incubation","cross_branch","high_risk","refutation"], default="new_mechanism")
    sp_add.add_argument("--parent-id", default="baseline_stage_a")
    sp_add.add_argument("--title", required=True)
    sp_add.add_argument("--tier", type=int, choices=[1, 2, 3], required=True)
    sp_add.add_argument("--stage", choices=["A", "B"], default="A")
    sp_add.add_argument("--is-baseline", action="store_true")
    sp_add.add_argument("--supporting-stage-a-node", default="")
    sp_add.add_argument("--hypothesis", required=True)
    sp_add.add_argument("--bottleneck", required=True)
    sp_add.add_argument("--expected-signature", required=True)
    sp_add.add_argument("--falsification", required=True)
    sp_add.add_argument("--coupled-components", default="", help="Comma-separated co-dependent pair (e.g. 'high_mask,asym_decoder')")
    sp_add.add_argument("--calibration-bracket", default="", help="Native Tier-1 calibration bracket (e.g. 'lr:[0.3x,1x,3x]')")
    sp_add.add_argument("--tier3-reason", default="")
    sp_add.add_argument("--inspiration-card", default="")
    sp_add.add_argument("--branch", default="")
    sp_add.add_argument("--commit", default="")
    sp_add.set_defaults(func=cmd_add_node)

    sp_res = sub.add_parser("record-result", help="Record metrics, diagnostics, run_history & serendipity")
    add_common(sp_res)
    sp_res.add_argument("--node-id", required=True)
    sp_res.add_argument("--status", choices=["completed", "keep", "discard", "crash", "milestone"], required=True)
    sp_res.add_argument("--run-id", default="")
    sp_res.add_argument("--commit", default="")
    sp_res.add_argument("--metrics-json", default="")
    sp_res.add_argument("--metrics-file", default="")
    sp_res.add_argument("--diagnostics-json", default="")
    sp_res.add_argument("--diagnostics-file", default="")
    sp_res.add_argument("--slice-metrics-json", default="", help="Optional JSON dict of numeric per-slice metrics")
    sp_res.add_argument("--slice-evidence", default="")
    sp_res.add_argument("--scaling-evidence", default="", help="Verified multi-scale slope evidence for scale-inverted ideas")
    sp_res.add_argument("--serendipity-note", default="", help="Unexpected major gain on secondary axis / universal SOTA flaw")
    sp_res.add_argument("--fidelity-verified", action="store_true", help="Mark implementation fidelity/toy sanity verified")
    sp_res.add_argument("--note", default="")
    sp_res.set_defaults(func=cmd_record_result)

    sp_rev = sub.add_parser("record-review", help="Record independent Critic verdict (enforces Pre-Kill Fidelity & Reserve anti-loop)")
    add_common(sp_rev)
    sp_rev.add_argument("--wave", type=int, required=True)
    sp_rev.add_argument("--node-id", required=True)
    sp_rev.add_argument("--verdict", choices=list(VALID_VERDICTS + planner.PIVOTS), required=True)
    sp_rev.add_argument("--approve-stage-b", action="store_true")
    sp_rev.add_argument("--mark-milestone", action="store_true")
    sp_rev.add_argument("--fidelity-verified", action="store_true", help="Required before KILL on a Tier-1 node")
    sp_rev.add_argument("--slice-evidence", default="", help="Record targeted error-slice evidence directly during Critic review (Stage-B Path B)")
    sp_rev.add_argument("--scaling-evidence", default="", help="Record verified multi-scale slope evidence directly during Critic review (Stage-B Path C)")
    sp_rev.add_argument("--serendipity-note", default="", help="Record serendipity discovery note directly during Critic review")
    sp_rev.add_argument("--park-reason", default="", help="Reason when verdict=PARK (slice_highlight|underpowered_sample|positive_mean_trend)")
    sp_rev.add_argument("--reopen-trigger", default="", help="Condition to revisit parked node later")
    sp_rev.add_argument("--park-priority", type=float, default=None, help="Priority score (1-5) for Reserve Pool ranking")
    sp_rev.add_argument("--reserve-capacity", type=int, default=None, help="Override Reserve Pool capacity (default from policy/spec: 8)")
    sp_rev.add_argument("--pareto-override-reason", default="", help="Required to override Pareto Protection Gate on KILL")
    sp_rev.add_argument("--reject-graduation-reason", default="", help="Explicit reason when declining to graduate a graduation_ready candidate to Stage-B")
    sp_rev.add_argument("--allow-wip-overflow", action="store_true", help="Explicitly override Active Focus WIP cap (M)")
    sp_rev.add_argument("--scores-json", default="{}")
    sp_rev.add_argument("--rationale", required=True)
    sp_rev.add_argument("--directive", required=True)
    sp_rev.set_defaults(func=cmd_record_review)

    sp_add_b = sub.add_parser("add-nodes-batch", help="Atomically pre-register multiple nodes from JSON file or stdin ('-')")
    add_common(sp_add_b)
    sp_add_b.add_argument("--file", required=True, help="JSON file path or '-' for stdin")
    sp_add_b.set_defaults(func=cmd_add_nodes_batch)

    sp_rev_b = sub.add_parser("record-review-batch", help="Atomically record multiple Critic reviews from JSON file or stdin ('-')")
    add_common(sp_rev_b)
    sp_rev_b.add_argument("--file", required=True, help="JSON file path or '-' for stdin")
    sp_rev_b.add_argument("--wave", type=int, default=None, help="Default wave number if omitted per item")
    sp_rev_b.set_defaults(func=cmd_record_review_batch)

    sp_q = sub.add_parser("query", help="Read-only targeted L2 history lookup across tree.json & reviews")
    add_common(sp_q)
    sp_q.add_argument("--nodes", default="", help="Comma-separated node IDs")
    sp_q.add_argument("--family", default="", help="Method family filter (case-insensitive substring)")
    sp_q.add_argument("--keyword", default="", help="Keyword filter across title/hypothesis/rationale/directive")
    sp_q.add_argument("--top-stage-e", type=int, default=0, help="Include top K nodes by Stage-E macro_bacc")
    sp_q.add_argument("--include-reviews", action="store_true", help="Attach latest review rationale/directive snippets")
    sp_q.add_argument("--max-chars", type=int, default=3600, help="Output char cap (default: 3600)")
    sp_q.add_argument("--format", choices=["text", "json"], default="text")
    sp_q.set_defaults(func=cmd_query)

    sp_reopen = sub.add_parser("reopen-node", help="Reopen a parked candidate from the Reserve Pool (max 1 revisit)")
    add_common(sp_reopen)
    sp_reopen.add_argument("--node-id", required=True)
    sp_reopen.add_argument("--rationale", required=True)
    sp_reopen.add_argument("--force-with-active-frontier", action="store_true", help="Allow reopening while active frontier exists ONLY if new evidence matched reopen_trigger")
    sp_reopen.set_defaults(func=cmd_reopen_node)

    sp_gate = sub.add_parser("check-stage-b", help="Check code-enforced Stage-A->B promotion gate")
    add_common(sp_gate)
    sp_gate.add_argument("--node-id", required=True)
    sp_gate.add_argument("--allow-baseline", action="store_true")
    sp_gate.set_defaults(func=cmd_check_stage_b)

    sp_rt = sub.add_parser("runtime", help="Get or update daemon runtime state (multi-run active_run_ids) on NAS")
    add_common(sp_rt)
    sp_rt.add_argument("action", choices=["get", "set"])
    sp_rt.add_argument("--phase", default=None)
    sp_rt.add_argument("--wave", type=int, default=None)
    sp_rt.add_argument("--active-run-id", default=None, help="Legacy single run_id (appends; empty string clears)")
    sp_rt.add_argument("--active-run-ids", default=None, help="Replace active_run_ids with comma-separated list")
    sp_rt.add_argument("--add-run-id", default="", help="Add comma-separated run_id(s) without dropping sibling runs")
    sp_rt.add_argument("--remove-run-id", default="", help="Remove comma-separated run_id(s)")
    sp_rt.add_argument("--clear-runs", action="store_true", help="Clear all active_run_ids")
    sp_rt.add_argument("--active-nodes", default=None)
    sp_rt.set_defaults(func=cmd_runtime)

    sp_j = sub.add_parser("append-journal", help="Append mechanistic calibration note to journal.md")
    add_common(sp_j)
    sp_j.add_argument("--heading", required=True)
    sp_j.add_argument("--body", required=True)
    sp_j.set_defaults(func=cmd_append_journal)

    sp_rd = sub.add_parser("render-docs", help="Render curated research/*.md docs on NAS")
    add_common(sp_rd)
    sp_rd.set_defaults(func=cmd_render_docs)

    sp_gh = sub.add_parser("sync-github", help="Commit & optionally push research/*.md to curated branch")
    add_common(sp_gh)
    sp_gh.add_argument("--github-repo", default="", help="Confirmed target GitHub repo (owner/repo or URL)")
    sp_gh.add_argument("--branch", default="")
    sp_gh.add_argument("--message", default="")
    sp_gh.add_argument("--push", action="store_true")
    sp_gh.set_defaults(func=cmd_sync_github)

    sp_vm = sub.add_parser(
        "validate-mission",
        help="Validate a Mission Charter (Red blockers, Yellow suggestions, optional live NAS pre-flight & gated write)",
    )
    sp_vm.add_argument("--mission-file", default="", help="Local mission.md path, NAS path, or '-' to read from stdin")
    sp_vm.add_argument("--project-dir", default="", help="NAS project directory (reads/writes <project-dir>/.autoresearch/mission.md)")
    sp_vm.add_argument("--server", help="Specific SSH server from cluster.json")
    sp_vm.add_argument("--config", help="Optional path to cluster.json")
    sp_vm.add_argument("--local", action="store_true", help="Force direct local POSIX access")
    sp_vm.add_argument("--offline", action="store_true", help="Text/schema validation only (skip live NAS/conda path probes)")
    sp_vm.add_argument("--strict", action="store_true", help="Treat Yellow quality warnings as blocking errors")
    sp_vm.add_argument("--write-to-nas", action="store_true", help="Atomically write mission.md onto NAS ONLY IF validation passes")
    sp_vm.add_argument("--format", choices=["text", "json"], default="text")
    sp_vm.set_defaults(func=cmd_validate_mission)

    sp_hitl = sub.add_parser("hitl", help="List, add, or cancel Human-in-the-Loop directives on NAS")
    add_common(sp_hitl)
    sp_hitl.add_argument("--action", choices=["list", "add", "cancel"], required=True)
    sp_hitl.add_argument("--directive-action", choices=list(VALID_HITL_ACTIONS), default="guide")
    sp_hitl.add_argument("--node-id", default="")
    sp_hitl.add_argument("--text", default="")
    sp_hitl.add_argument("--priority", choices=["high", "normal"], default="high")
    sp_hitl.add_argument("--sticky", action="store_true")
    sp_hitl.add_argument("--directive-id", default="")
    sp_hitl.set_defaults(func=cmd_hitl)

    sub.choices["validate-mission"].add_argument("--research-mode", choices=policy.MODES,
        help="Attest explicit user choice. Required with --write-to-nas.")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
