#!/usr/bin/env python3
"""Event-driven zero-token outer research daemon for ccf-autoresearch.

Replaces fragile self-scheduled cron pings inside a single long chat session.
Key guarantees:
  1. Zero-token concurrent monitoring across ALL `active_run_ids` (uses
     `remote_gpu.py wait` for single runs and non-blocking round-robin
     `remote_gpu.py status --verify-live --format json` when multiple runs are
     active so no sibling run is ever blocked or orphaned).
  2. No double-repair bug on partially failed batches: once a failed job inside
     a multi-job run has been repaired via a replacement run, remaining healthy
     sibling jobs finish cleanly under `all_finished` and are aggregated
     without re-triggering Repair on the already-repaired failure.
  3. Harness-level anti-cheating kill-switch: after every Builder or Repair
     turn, the daemon itself runs `verify_eval_locks()` and re-checks Stage-B
     authorization—immediately killing any unauthorized/tampered runs.
  4. Seamless `--codex-mode remote` support: automatically mirrors the tiny
     (~60 KB) `ccf-autoresearch` skill & `remote_gpu.py` onto NAS
     (`.autoresearch/skill_runtime/`) so remote Linux Codex turns never hit
     non-existent Mac `/Users/...` paths.
  5. Full NAS audit logging: saves every Critic / Builder / Repair transcript
     directly onto NAS (`.autoresearch/runtime/logs/`), zero files on Mac.

Python 3.7+ compatible, zero external dependencies.
"""

import argparse
import json
import os
import posixpath
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from reasoning_profiles import (  # noqa: E402
    PROFILES,
    advisory_prompt,
    builder_stage,
    choose_critic_stage,
    clamp_effort_to_ceiling,
    next_fallback_effort,
    planning_groups,
)
from nas_bridge import (  # noqa: E402
    NASBridge,
    build_ssh_cmd,
    load_cluster_config,
    resolve_rgo_script,
)
from research_state import (  # noqa: E402
    apply_result_to_tree,
    ar_paths,
    auto_record_baseline_review,
    build_mission_digest,
    check_stage_b_gate,
    format_mission_report,
    format_summary_text,
    get_active_frontier_nodes,
    get_reserve_pool_nodes,
    normalize_runtime,
    render_all_docs,
    validate_mission_text,
    verify_eval_locks,
)


DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_REASONING = "high"
# Standard service tier by default for overnight unattended runs (saves 33%-50% vs `priority` markup;
# pass `--service-tier priority` explicitly only when interactive fast speed is needed).
DEFAULT_TIER = ""
DEFAULT_CONTROL_SERVER = os.environ.get("CCF_AR_CONTROL_SERVER", "").strip() or None
EFFORT_CEILING_CACHE = {}  # type: Dict[Tuple[str, str], str]


def resolve_codex_bin() -> str:
    """Locate `codex` binary even in non-interactive shells (e.g. ~/.local/bin/codex)."""
    found = shutil.which("codex")
    if found:
        return found
    for cand in (
        os.path.expanduser("~/.local/bin/codex"),
        "/usr/local/bin/codex",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return "codex"


def is_current_host(server_cfg: Dict[str, Any]) -> bool:
    """Check whether server_cfg refers to the machine currently running this daemon."""
    if sys.platform == "darwin":
        return False
    host = socket.gethostname().lower()
    name = str(server_cfg.get("name") or "").lower()
    ssh_host = str(server_cfg.get("ssh_host") or "").lower()
    if host and (host == name or host == ssh_host):
        return True
    # Match common lab suffix conventions (e.g. hostname 'node-01' vs server name 'gpu-01')
    if "-" in name and host.endswith("-" + name.split("-")[-1]):
        return True
    return False


def log_line(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("[{}][ccf-autoresearch-daemon] {}".format(ts, msg), flush=True)


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def run_cmd(
    cmd: List[str], timeout: Optional[int] = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=timeout,
    )


def run_rgo(
    rgo_script: str,
    rgo_args: List[str],
    config_path: Optional[str] = None,
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess:
    cmd = [sys.executable, rgo_script] + list(rgo_args)
    if config_path and "--config" not in rgo_args:
        cmd.extend(["--config", config_path])
    return run_cmd(cmd, timeout=timeout)


def save_turn_log_on_nas(
    bridge: NASBridge,
    paths: Dict[str, str],
    wave: int,
    role: str,
    rc: int,
    stdout: str,
    stderr: str,
) -> str:
    """Persist full Codex turn transcript onto NAS (never Mac) for overnight auditability."""
    logs_dir = posixpath.join(paths["root"], "runtime", "logs")
    log_path = posixpath.join(
        logs_dir, "wave-{:03d}-{}-{}.log".format(wave, role, now_stamp())
    )
    content = (
        "=== Wave {:03d} | Role: {} | Exit Code: {} | Time: {} ===\n\n"
        "--- STDOUT ---\n{}\n\n"
        "--- STDERR ---\n{}\n"
    ).format(wave, role, rc, now_stamp(), stdout or "", stderr or "")
    try:
        bridge.write_text_atomic(log_path, content)
    except Exception as exc:
        log_line("Warning: failed to persist turn log to NAS: {}".format(exc))
    return log_path


def remap_nas_path(
    path: str, target_nas_root: str, known_nas_roots: List[str]
) -> str:
    """Rewrite any known cluster NAS mount prefix to target_nas_root (e.g. /home/.../nas -> /data/.../nas)."""
    if not path or not target_nas_root:
        return path
    dst = target_nas_root.rstrip("/")
    roots = sorted(
        {str(r).rstrip("/") for r in known_nas_roots if r and str(r).rstrip("/") != dst},
        key=len,
        reverse=True,
    )
    for src in roots:
        if path == src:
            return dst
        if path.startswith(src + "/"):
            return dst + path[len(src):]
    return path


def prepare_runtime_paths(
    bridge: NASBridge,
    paths: Dict[str, str],
    rgo_script: str,
    args: argparse.Namespace,
) -> Dict[str, str]:
    """Resolve script/reference paths and CLI flags valid inside the target Codex runtime."""
    if args.codex_mode == "remote":
        # Mirror tiny skill (~60 KB) onto NAS; prefer the remote host's own remote_gpu.py if installed
        # so server-specific optimizations (e.g. local bypass / admission locks) are preserved!
        nas_skill_dir = posixpath.join(paths["root"], "skill_runtime")
        nas_rgo_dir = posixpath.join(paths["root"], "rgo_runtime")
        remote_rgo_path = posixpath.join(nas_rgo_dir, "remote_gpu.py")
        if not args.dry_run:
            bridge.mirror_local_dir_to_nas(SKILL_DIR, nas_skill_dir)
            chk = bridge.run_shell(
                'p="$HOME/.codex/skills/remote-gpu-orchestrator/scripts/remote_gpu.py"; '
                'if [ -f "$p" ]; then echo "$p"; fi',
                timeout=20,
            )
            found_remote_rgo = (chk.stdout or "").strip().splitlines()
            if chk.returncode == 0 and found_remote_rgo and found_remote_rgo[-1].strip():
                remote_rgo_path = found_remote_rgo[-1].strip()
            elif os.path.isfile(rgo_script):
                rgo_parent = os.path.dirname(os.path.abspath(rgo_script))
                bridge.mirror_local_dir_to_nas(rgo_parent, nas_rgo_dir)
        state_flags = "--project-dir {} --local".format(shlex.quote(args.project_dir))
        # Only forward --config to remote Linux commands if that path actually exists on the remote host
        # (never leak a local macOS /Users/.../cluster.json path into remote Linux turns).
        rgo_flags = ""
        if args.config:
            cfg_str = str(args.config)
            looks_macos_local = cfg_str.startswith("/Users/") or (
                sys.platform == "darwin" and not bridge.isfile(cfg_str)
            )
            if not looks_macos_local:
                rgo_flags = " --config {}".format(shlex.quote(cfg_str))
        return {
            "skill_dir": nas_skill_dir,
            "state_script": posixpath.join(nas_skill_dir, "scripts", "research_state.py"),
            "lit_script": posixpath.join(nas_skill_dir, "scripts", "lit_search.py"),
            "rgo_script": remote_rgo_path,
            "state_flags": state_flags,
            "rgo_flags": rgo_flags,
            "edit_guidance": (
                "You are running directly on the remote Linux node with NAS mounted at `{}`."
            ).format(args.project_dir),
        }

    # Local `codex exec` mode (Mac orchestrating NAS via SSH, or directly on a Linux server)
    flags = ["--project-dir", shlex.quote(args.project_dir)]
    if args.server:
        flags.extend(["--server", shlex.quote(args.server)])
    if args.config:
        flags.extend(["--config", shlex.quote(args.config)])
    if args.local:
        flags.append("--local")
    rgo_flags = " --config {}".format(shlex.quote(args.config)) if args.config else ""
    if bridge.is_remote:
        edit_guidance = (
            "IMPORTANT (Mac -> SSH-to-NAS): Do NOT git clone or download the project repo onto Mac! "
            "Access NAS files over SSH. Never start nested Codex sessions."
        )
    else:
        edit_guidance = "NAS repo is mounted directly on this host."
    return {
        "skill_dir": SKILL_DIR,
        "state_script": os.path.join(SCRIPT_DIR, "research_state.py"),
        "lit_script": os.path.join(SCRIPT_DIR, "lit_search.py"),
        "rgo_script": rgo_script,
        "state_flags": " ".join(flags),
        "rgo_flags": rgo_flags,
        "edit_guidance": edit_guidance,
    }


def invoke_codex_turn(
    prompt: str,
    repo_dir: str,
    codex_mode: str,
    rgo_script: str,
    model: str,
    reasoning_effort: str,
    service_tier: str,
    config_path: Optional[str] = None,
    server: Optional[str] = None,
    dry_run: bool = False,
    timeout: int = 1800,
    max_retries: int = 1,
) -> Tuple[int, str, str]:
    """Invoke a single fresh-context Codex turn with automatic timeout capture, effort fallback ladder & bounded retry."""
    max_attempts = max(1, 1 + int(max_retries))
    attempt = 0
    effort_steps = 0
    last_rc = 1
    last_out = ""
    last_err = ""
    cache_key = (codex_mode, model or "")
    cached_cap = EFFORT_CEILING_CACHE.get(cache_key)
    cur_effort = clamp_effort_to_ceiling(reasoning_effort, cached_cap) if cached_cap else reasoning_effort
    if cached_cap and cur_effort != reasoning_effort:
        log_line(
            "Using cached backend effort ceiling '{}' (clamped from '{}') to skip redundant probe.".format(
                cur_effort, reasoning_effort
            )
        )

    while attempt < max_attempts:
        try:
            if codex_mode == "remote":
                rgo_args = [
                    "codex-remote",
                    "--workdir",
                    repo_dir,
                    "--prompt",
                    prompt,
                    "--model",
                    model,
                    "--reasoning-effort",
                    cur_effort,
                    "--service-tier",
                    service_tier,
                ]
                if server:
                    rgo_args.extend(["--server", server])
                if dry_run:
                    log_line("[DRY-RUN] would run remote_gpu.py {}".format(" ".join(rgo_args[:6])))
                    return 0, "[dry-run]", ""
                res = run_rgo(rgo_script, rgo_args, config_path=config_path, timeout=timeout)
                last_rc, last_out, last_err = res.returncode, res.stdout, res.stderr
            else:
                cmd = [resolve_codex_bin(), "exec"]
                if model:
                    cmd.extend(["-m", model])
                if cur_effort:
                    cmd.extend(["-c", "model_reasoning_effort={}".format(cur_effort)])
                if service_tier:
                    cmd.extend(["-c", "service_tier={}".format(service_tier)])
                cmd.extend(
                    [
                        "--skip-git-repo-check",
                        "--dangerously-bypass-approvals-and-sandbox",
                    ]
                )
                if os.path.isdir(repo_dir):
                    cmd.extend(["-C", repo_dir])
                cmd.append(prompt)

                if dry_run:
                    log_line("[DRY-RUN] would invoke local codex exec ({} chars prompt)".format(len(prompt)))
                    return 0, "[dry-run]", ""
                res = run_cmd(cmd, timeout=timeout)
                last_rc, last_out, last_err = res.returncode, res.stdout, res.stderr

            if last_rc == 0:
                return last_rc, last_out, last_err

            # Auto-fallback along ladder WITHOUT consuming timeout/crash retry budget.
            # Inspect BOTH stderr and stdout because `remote_gpu.py codex-remote` merges stderr via `2>&1 | tee`.
            err_low = "{}\n{}".format(last_err or "", last_out or "").lower()
            if (
                cur_effort
                and effort_steps < 4
                and ("reasoning" in err_low or "effort" in err_low)
                and any(tok in err_low for tok in ("invalid", "unsupported", "unknown", "expected one of"))
            ):
                fb = next_fallback_effort(cur_effort)
                if fb:
                    effort_steps += 1
                    EFFORT_CEILING_CACHE[cache_key] = fb
                    log_line(
                        "Backend rejected reasoning_effort='{}'; stepping down to '{}' (fallback {}/4, cached for session) and retrying...".format(
                            cur_effort, fb, effort_steps
                        )
                    )
                    cur_effort = fb
                    continue

            attempt += 1
            if attempt < max_attempts:
                log_line(
                    "Codex turn failed rc={} (attempt {}/{}). Retrying once cleanly...".format(
                        last_rc, attempt, max_attempts
                    )
                )
                time.sleep(10)
        except subprocess.TimeoutExpired as exc:
            attempt += 1
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            last_rc = 124
            last_out = out_s
            last_err = "Codex turn timed out after {}s.\n{}".format(timeout, err_s)
            log_line(
                "Codex turn TIMEOUT after {}s (attempt {}/{}).".format(
                    timeout, attempt, max_attempts
                )
            )
            if attempt < max_attempts:
                time.sleep(10)

    return last_rc, last_out, last_err


def _detect_bridge_nas_root(project_dir: str, known_nas_roots: List[str]) -> str:
    for r in sorted(known_nas_roots, key=len, reverse=True):
        rr = r.rstrip("/")
        if project_dir == rr or project_dir.startswith(rr + "/"):
            return rr
    return ""


def auto_ingest_completed_runs(
    bridge: NASBridge,
    paths: Dict[str, str],
    spec: Dict[str, Any],
    rgo_script: str,
    args: argparse.Namespace,
    completed_runs: List[Dict[str, Any]],
    active_node_ids: List[str],
) -> Tuple[List[str], str, bool]:
    """Zero-token deterministic Python ingester: reads NAS metrics.json/diagnostics.json, updates tree.json & builds compact evidence packet."""
    if not completed_runs:
        return [], "(no completed runs this wave)", False

    tree = bridge.read_json(paths["tree"])
    nodes = tree.get("nodes", {}) or {}
    known_nas_roots = []  # type: List[str]
    try:
        cfg = load_cluster_config(args.config)
        if cfg.get("nas_root"):
            known_nas_roots.append(str(cfg["nas_root"]))
        for s in cfg.get("servers", []):
            if s.get("nas_root"):
                known_nas_roots.append(str(s["nas_root"]))
    except Exception:
        pass
    bridge_nas_root = _detect_bridge_nas_root(args.project_dir, known_nas_roots)

    ingested_ids = []  # type: List[str]
    evidence_lines = []  # type: List[str]
    any_updated = False
    has_unmatched = False

    # Process failed/partial runs BEFORE clean `done` runs so a stale killed job from an earlier repaired run
    # can NEVER overwrite a replacement run's completed metrics!
    ordered_runs = sorted(
        completed_runs,
        key=lambda item: 1 if str(item.get("outcome") or "done") == "done" else 0,
    )

    for r in ordered_runs:
        rid = str(r.get("run_id") or "")
        outcome = str(r.get("outcome") or "done")
        if not rid:
            continue
        if args.dry_run:
            has_unmatched = True
            evidence_lines.append("- [DRY-RUN] Run `{}` (outcome={})".format(rid, outcome))
            continue

        st_args = ["status", "--run-id", rid, "--format", "json"]
        if args.server:
            st_args.extend(["--server", args.server])
        try:
            st_res = run_rgo(rgo_script, st_args, config_path=args.config, timeout=45)
            data = parse_json_safe(st_res.stdout) if st_res.returncode == 0 else {}
        except Exception:
            data = {}
        manifest = data.get("manifest", {}) or {}
        statuses = data.get("statuses", {}) or {}
        jobs = manifest.get("jobs", []) or []

        if not jobs:
            has_unmatched = True
            evidence_lines.append(
                "- [MANUAL-CHECK NEEDED] Run `{}` (outcome={}) had no inspectable jobs in manifest. Aggregate excerpt:\n{}".format(
                    rid, outcome, str(r.get("summary", ""))[:1200]
                )
            )
            continue

        for j in jobs:
            jid = str(j.get("job_id") or "")
            job_dir = str(j.get("job_dir") or posixpath.join(str(data.get("run_dir") or ""), "jobs", jid))
            if bridge_nas_root and known_nas_roots:
                job_dir = remap_nas_path(job_dir, bridge_nas_root, known_nas_roots)
            m_path = posixpath.join(job_dir, "metrics.json")
            d_path = posixpath.join(job_dir, "diagnostics.json")
            metrics = {}  # type: Dict[str, Any]
            diagnostics = {}  # type: Dict[str, Any]
            try:
                metrics = bridge.read_json(m_path, default={}) or {}
            except Exception:
                metrics = {}
            try:
                diagnostics = bridge.read_json(d_path, default={}) or {}
            except Exception:
                diagnostics = {}

            target_nid = ""
            if jid in nodes:
                target_nid = jid
            elif str(metrics.get("node_id") or "") in nodes:
                target_nid = str(metrics["node_id"])
            elif len(jobs) == 1 and len(active_node_ids) == 1 and active_node_ids[0] in nodes:
                target_nid = active_node_ids[0]

            if not target_nid:
                has_unmatched = True
                evidence_lines.append(
                    "- [MANUAL-CHECK NEEDED] Run `{rid}` job `{jid}` (outcome={out}, dir=`{jdir}`) did not match any node_id in tree.json. "
                    "Aggregate excerpt: {agg}".format(
                        rid=rid, jid=jid, out=outcome, jdir=job_dir, agg=str(r.get("summary", ""))[:600]
                    )
                )
                continue

            jstate = str((statuses.get(jid) or {}).get("state") or ("done" if outcome == "done" else "failed"))
            rec_status = "completed" if (jstate == "done" and bool(metrics)) else "crash"
            n_existing = nodes[target_nid]

            # Never let a stale killed/failed job with empty metrics (e.g. from partial_done_after_repair)
            # overwrite a node that already has completed metrics!
            if (
                rec_status == "crash"
                and not metrics
                and n_existing.get("status") in ("completed", "keep", "milestone")
                and bool(n_existing.get("metrics"))
            ):
                evidence_lines.append(
                    "- [SUPERSEDED-BY-REPAIR] Node `{nid}` old failed/killed job `{jid}` in run `{rid}` skipped (preserved completed metrics).".format(
                        nid=target_nid, jid=jid, rid=rid
                    )
                )
                continue

            already = rid in (n_existing.get("run_ids") or [])
            if not already:
                rec = apply_result_to_tree(
                    bridge=bridge,
                    paths=paths,
                    spec=spec,
                    tree=tree,
                    node_id=target_nid,
                    status=rec_status,
                    metrics=metrics,
                    diagnostics=diagnostics,
                    run_id=rid,
                    note="0-token auto-ingest ({}/{})".format(outcome, jstate),
                    render_docs=False,
                )
                any_updated = True
            else:
                pk = spec.get("primary_metric", "primary_metric")
                rec = {
                    "node_id": target_nid,
                    "status": n_existing.get("status"),
                    "primary_metric": (n_existing.get("metrics") or {}).get(pk),
                    "delta_vs_baseline": (n_existing.get("run_history") or [{}])[-1].get("delta_vs_baseline"),
                    "unconverged_or_grokking_flag": n_existing.get("unconverged_or_grokking_flag", False),
                    "unconverged_reasons": n_existing.get("unconverged_reasons", []),
                    "serendipity_flag": n_existing.get("serendipity_flag", False),
                    "serendipity_note": n_existing.get("serendipity_note", ""),
                }
            if target_nid not in ingested_ids:
                ingested_ids.append(target_nid)
            grad_norm = diagnostics.get("target_module_grad_norm")
            slices = diagnostics.get("slice_metrics") or {}
            evidence_lines.append(
                "- [AUTO-INGESTED] Node `{nid}` (run=`{rid}`, job=`{jid}`, state=`{st}`): "
                "metric=`{val}` delta=`{delta}` ep=`{ep}` best_ep=`{bep}` | "
                "grok/unconv=`{grok}` {greasons} | serendipity=`{ser}` {snote} | "
                "grad_norm=`{gn}` | slices=`{sl}` | dir=`{jdir}`".format(
                    nid=target_nid,
                    rid=rid,
                    jid=jid,
                    st=rec["status"],
                    val=rec["primary_metric"],
                    delta=rec["delta_vs_baseline"],
                    ep=metrics.get("epochs_completed", "-"),
                    bep=metrics.get("best_epoch", "-"),
                    grok=rec["unconverged_or_grokking_flag"],
                    greasons=";".join(rec.get("unconverged_reasons") or [])[:160],
                    ser=rec["serendipity_flag"],
                    snote=(rec.get("serendipity_note") or "")[:120],
                    gn=grad_norm if grad_norm is not None else "-",
                    sl=json.dumps(slices, ensure_ascii=False)[:180] if slices else "{}",
                    jdir=job_dir,
                )
            )

    if any_updated and not args.dry_run:
        render_all_docs(bridge, spec, tree)

    return ingested_ids, "\n".join(evidence_lines)[:4800], has_unmatched


def fetch_idle_gpu_snapshot(rgo_script: str, args: argparse.Namespace) -> str:
    """Zero-token idle-GPU snapshot to inline into Builder/Repair prompts (saves a tool roundtrip)."""
    if getattr(args, "dry_run", False) or not os.path.isfile(rgo_script):
        return ""
    try:
        res = run_rgo(rgo_script, ["probe"], config_path=args.config, timeout=25)
        if res.returncode != 0:
            return ""
        lines = (res.stdout or "").splitlines()
        out = []  # type: List[str]
        for ln in lines:
            if ln.startswith("| Server |") or ln.startswith("|---") or "| IDLE |" in ln:
                out.append(ln)
            if len(out) >= 18:
                break
        if len(out) <= 2:
            return "(No IDLE GPUs detected in pre-probe; run `remote_gpu.py probe` to verify live availability.)"
        return "\n".join(out)
    except Exception:
        return ""


def build_critic_prompt(
    rt_paths: Dict[str, str],
    project_dir: str,
    wave: int,
    completed_runs: List[Dict[str, Any]],
    mission_digest: str = "",
    summary_text: str = "",
    eval_status: str = "VERIFIED OK",
    evidence_packet: str = "",
    critic_stage: str = "critic",
) -> str:
    run_ids = [r.get("run_id", "") for r in completed_runs if r.get("run_id")]
    inlined_evidence = evidence_packet or "(no new runs; review unreviewed nodes in tree)"
    light_note = (
        "\n[LIGHTWEIGHT CRITIC MODE]: This wave contains only routine unconverged/crashed/baseline signals. "
        "Keep reasoning crisp and concise; issue EXTEND/DIAGNOSE/PIVOT cleanly without over-analyzing.\n"
        if critic_stage == "critic_light"
        else ""
    )

    return (
        "You are the INDEPENDENT CCF-A AREA CHAIR CRITIC for Wave {wave:03d}.{light_note}\n"
        "You have ZERO sunk-cost attachment to previous code edits. Do NOT edit repo code and do NOT dispatch GPU jobs.\n"
        "**TOKEN-SAVING RULE**: All state, eval SHA256 verification, and auto-ingested NAS metrics/diagnostics are "
        "already pre-fetched at 0 tokens below. Do NOT re-run `summary` or `verify-eval`, do NOT call `record-result` "
        "for nodes marked `[AUTO-INGESTED]`, and do NOT re-read `SKILL.md`/`exploration-ccfa.md`. Only open raw files "
        "or `{skill}/references/gatekeeper-critic.md` if an anomaly/unmatched run requires deeper inspection.\n\n"
        "### 0-Token Pre-Verified Eval Locks\n{eval_status}\n\n"
        "### Inlined Mission Digest (full file: `{proj}/.autoresearch/mission.md`)\n{mission_digest}\n\n"
        "### Inlined NAS Tree, Per-Slice Champions & Reserve Pool Summary\n{summary_text}\n\n"
        "### 0-Token Pre-Bundled Wave Evidence (runs: `{run_ids}`)\n{evidence}\n\n"
        "Mandatory Critic Rules:\n"
        "1. If any run is marked `[MANUAL-CHECK NEEDED]`, inspect its NAS outputs and record it via "
        "`python3 {state_script} record-result {state_flags} ...`.\n"
        "2. Anti-False-Negative Checks:\n"
        "   - **Full & Silent Pre-Grokking**: NEVER `KILL` if `best_epoch` is near end, `continuous_proxy_late_slope` "
        "improves, or `weight_norm`/rank drifts under saturated train loss -> issue `EXTEND`.\n"
        "   - **Scale Inversion**: If a high-ceiling Tier-1 idea trails slightly at tiny Stage-A scale, prefer `DIAGNOSE` "
        "(2-point scaling probe) before `KILL`; accept verified `--scaling-evidence` for Stage-B promotion.\n"
        "   - **Pre-Kill Fidelity Gate**: NEVER `KILL` a Tier-1 node without `--fidelity-verified` confirming bug-free "
        "gradients/loss scale & native hyperparam sanity; otherwise issue `DIAGNOSE` first.\n"
        "   - **Cross-Branch Synthesis**: Check Per-Slice Champions before `PIVOT`; suggest `A x B` synthesis if complementary.\n"
        "   - **Serendipity Alert**: Major unexpected secondary-axis breakthrough or universal SOTA flaw -> issue `REFRAME`.\n"
        "   - **Lazy Reserve Pool (`PARK`)**: Strong slice highlight (`slice_highlight`), underpowered sample/seeds "
        "(`underpowered_sample`), or positive mean trend (`positive_mean_trend`) while a stronger main branch runs -> "
        "`PARK` with `--park-reason` & `--reopen-trigger` (max 1 revisit; NEVER re-park revisited nodes).\n"
        "   - **Problem-Focused Novelty**: Judge novelty primarily by whether the target problem/bottleneck is solved.\n"
        "3. Record binding verdict(s) (`DEEPEN | EXTEND | DIAGNOSE | PARK | PIVOT | KILL | REFRAME`) via:\n"
        "   `python3 {state_script} record-review {state_flags} --wave {wave} --node-id <id> --verdict <V> ...`\n"
        "   (pass `--slice-evidence`, `--scaling-evidence`, or `--serendipity-note` directly on `record-review` when authorizing Stage-B Paths B/C or Serendipity!).\n"
        "   **IMPORTANT**: Include `[IMPL:routine]` (for checkpoint EXTEND, config/hyperparam bracket, multi-seed scaling) "
        "OR `[IMPL:core]` (for new loss/architecture/mechanism code) inside `--directive`, and prefix with `[NEW_IDEA]` "
        "ONLY if a brand-new hypothesis/theory turn is truly required! Optionally append 1 concise `append-journal` calibration note.\n"
        "4. Exit immediately once verdicts are recorded on NAS."
    ).format(
        wave=wave,
        light_note=light_note,
        eval_status=eval_status,
        proj=project_dir,
        mission_digest=mission_digest or "(see mission.md)",
        summary_text=summary_text or "(run summary)",
        skill=rt_paths["skill_dir"],
        state_script=rt_paths["state_script"],
        state_flags=rt_paths["state_flags"],
        run_ids=", ".join(run_ids) if run_ids else "(none)",
        evidence=inlined_evidence,
    )


def build_builder_prompt(
    rt_paths: Dict[str, str],
    project_dir: str,
    repo_dir: str,
    wave: int,
    max_gpus: int,
    plans: Optional[List[str]] = None,
    mission_digest: str = "",
    summary_text: str = "",
    eval_status: str = "VERIFIED OK",
    gpu_snapshot: str = "",
) -> str:
    if plans is None:
        research = (
            "- If PIVOT/kickoff/Strike>=2, mine literature via `python3 {lit_script} bundle {state_flags}` "
            "and save an Inspiration Card via `lit_search.py add-card`.\n"
        ).format(**rt_paths)
    elif plans:
        research = (
            "- Implement the approved Strategy plan in `{}` directly. Do NOT repeat literature exploration. "
            "If it conflicts with mission/Critic/eval locks, stop before dispatch.\n"
        ).format(", ".join(plans))
    else:
        research = (
            "- Execute the latest Critic directive directly (no extra planning turn needed; design any concrete "
            "controls/brackets/checkpoint resume right here before editing code).\n"
        )

    gpu_block = (
        "\n### 0-Token Idle-GPU Pre-Probe Snapshot\n{}\n".format(gpu_snapshot)
        if gpu_snapshot
        else ""
    )

    return (
        "You are the CCF-A RESEARCHER & BUILDER executing Wave {wave:03d}.\n"
        "ALL code/data/outputs MUST stay 100% on NAS (`{proj}` / `{repo}`). NEVER write project files to Mac. {edit_guidance}\n"
        "**HARD GPU QUOTA**: Total concurrent GPUs across ALL active jobs <= `{max_gpus}` (daemon enforces post-turn kill-switch).\n"
        "**TOKEN-SAVING RULE**: Mission digest, NAS tree summary, latest Critic directive, eval status, and idle GPUs "
        "are already inlined below at 0 tokens. Do NOT waste turns re-reading `SKILL.md` or `exploration-ccfa.md` or "
        "re-running `summary`/`verify-eval` (the daemon deterministically runs SHA256 `verify-eval` post-turn).\n\n"
        "### Eval Locks: {eval_status}\n"
        "### Inlined Mission Digest (full file: `{proj}/.autoresearch/mission.md`)\n{mission_digest}\n\n"
        "### Inlined NAS State & Latest Critic Directives\n{summary_text}\n"
        "{gpu_block}\n"
        "Execution checklist:\n"
        "{research}"
        "- On `EXTEND`: resume from NAS checkpoint with extended epochs (never arbitrarily truncate epochs).\n"
        "- On `DIAGNOSE`: run fidelity/toy check, 3-point native LR/WD/temp bracket, or 2-point scaling-slope probe.\n"
        "- On Reserve Pool reopen (only when active frontier exhausted or Critic approved): call "
        "`python3 {state_script} reopen-node {state_flags} --node-id <id> --rationale '...'` first.\n"
        "- On Stage-B `DEEPEN`: MUST pass `python3 {state_script} check-stage-b {state_flags} --node-id <stage_a_id>` "
        "and include a paired `baseline_stage_b` (`--stage B --is-baseline`) if not yet recorded.\n"
        "- Pre-register every new node via `python3 {state_script} add-node {state_flags} ...` (supports "
        "`--coupled-components` for co-dependent `(A+B)` and `--calibration-bracket` for native Tier-1 calibration; "
        "set `job_id` in `jobs.json` equal to `node_id` so 0-token auto-ingest matches results cleanly!).\n"
        "- Edit code cleanly on NAS `{repo}`, ensuring each job writes `$RGO_JOB_DIR/metrics.json` and "
        "`$RGO_JOB_DIR/diagnostics.json` (consult `{skill}/references/analysis-cv-ml.md` only if wiring diagnostics "
        "for the first time).\n"
        "- Dispatch 1..K parallel GPU jobs via `python3 {rgo} dispatch{rgo_flags}` **WITHOUT `--watch`** "
        "(keeping concurrent GPUs <= `{max_gpus}`).\n"
        "- Register ALL dispatched run_id(s) on NAS:\n"
        "  `python3 {state_script} runtime set {state_flags} --phase WAITING --wave {wave} --active-run-ids <run_ids> --active-nodes <node_ids>`\n"
        "- Exit cleanly immediately without waiting or creating cron timers."
    ).format(
        wave=wave,
        proj=project_dir,
        repo=repo_dir,
        max_gpus=max_gpus,
        edit_guidance=rt_paths["edit_guidance"],
        eval_status=eval_status,
        mission_digest=mission_digest or "(see mission.md)",
        summary_text=summary_text or "(run summary)",
        gpu_block=gpu_block,
        research=research,
        skill=rt_paths["skill_dir"],
        state_script=rt_paths["state_script"],
        state_flags=rt_paths["state_flags"],
        rgo=rt_paths["rgo_script"],
        rgo_flags=rt_paths["rgo_flags"],
    )


def build_repair_prompt(
    rt_paths: Dict[str, str],
    project_dir: str,
    repo_dir: str,
    wave: int,
    failed_run_id: str,
    sibling_run_ids: List[str],
    wait_payload: str,
    attempt: int,
    max_attempts: int,
    max_gpus: int,
    gpu_snapshot: str = "",
) -> str:
    gpu_block = (
        "\n### 0-Token Idle-GPU Pre-Probe Snapshot\n{}\n".format(gpu_snapshot)
        if gpu_snapshot
        else ""
    )
    return (
        "URGENT FAILURE RECOVERY (Attempt {att}/{max_att}) for Wave {wave:03d}, run `{run_id}`.\n"
        "Active sibling runs: `{siblings}` (do NOT drop/clobber healthy siblings). "
        "**HARD GPU QUOTA**: total concurrent GPUs <= `{max_gpus}`. {edit_guidance}\n"
        "{gpu_block}\n"
        "Failure event payload:\n```json\n{payload}\n```\n\n"
        "Instructions:\n"
        "1. Inspect exact error tail on NAS via `python3 {rgo} status{rgo_flags} --run-id {run_id} --verify-live`.\n"
        "2. Fix exact root cause in NAS repo `{repo}` (OOM -> adjust batch/grad-accum/`--min-vram-gb`; "
        "STALL/DEADLOCK -> check DDP/NCCL timeout/barriers or DataLoader `num_workers`; "
        "NaN/Inf -> lower LR / grad clip / fp16->bf16; code/env bug -> minimal fix). Do NOT touch locked eval files.\n"
        "3. Re-dispatch ONLY the failed/stalled job(s) via `python3 {rgo} dispatch{rgo_flags}` WITHOUT `--watch`.\n"
        "4. APPEND replacement run_id without dropping siblings:\n"
        "   `python3 {state_script} runtime set {state_flags} --phase WAITING --add-run-id <new_run_id>`\n"
        "   (Pass `--remove-run-id {run_id}` only if NO healthy jobs remain inside `{run_id}`.)\n"
        "5. If unrecoverable, record `crash` in tree.json and exit."
    ).format(
        att=attempt,
        max_att=max_attempts,
        wave=wave,
        run_id=failed_run_id,
        siblings=", ".join(sibling_run_ids) if sibling_run_ids else "(none)",
        max_gpus=max_gpus,
        edit_guidance=rt_paths["edit_guidance"],
        gpu_block=gpu_block,
        payload=wait_payload[:3000],
        rgo=rt_paths["rgo_script"],
        rgo_flags=rt_paths["rgo_flags"],
        repo=repo_dir,
        state_script=rt_paths["state_script"],
        state_flags=rt_paths["state_flags"],
    )


def parse_json_safe(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        idx = text.rfind("{")
        if idx >= 0:
            try:
                return json.loads(text[idx:])
            except Exception:
                return {}
        return {}


def has_live_sibling_jobs(wait_json: Dict[str, Any]) -> bool:
    """Check whether a run that fired `any_fail_or_done` still has healthy running/queued jobs."""
    for key in ("running_jobs", "queued_jobs", "active_jobs"):
        val = wait_json.get(key)
        if isinstance(val, list) and len(val) > 0:
            return True
        if isinstance(val, int) and val > 0:
            return True
    if int(wait_json.get("queued_count", 0) or 0) > 0:
        return True
    counts = wait_json.get("counts") or wait_json.get("summary")
    if isinstance(counts, dict):
        if int(counts.get("running", 0) or 0) > 0 or int(counts.get("queued", 0) or 0) > 0:
            return True
    return False


def evaluate_status_payload(
    data: Dict[str, Any], notify_on: str = "any_fail_or_done"
) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Mirror remote_gpu.py wait evaluation on a `status --verify-live --format json` payload."""
    manifest = data.get("manifest", {}) or {}
    statuses = data.get("statuses", {}) or {}
    jobs = manifest.get("jobs", []) or []
    queued = manifest.get("queued_jobs", []) or []

    job_ids = []  # type: List[str]
    seen = set()
    for j in jobs:
        jid = j.get("job_id")
        if jid and jid not in seen:
            seen.add(jid)
            job_ids.append(jid)
    for jid in statuses.keys():
        if jid not in seen:
            seen.add(jid)
            job_ids.append(jid)

    failed_jobs = []  # type: List[Dict[str, Any]]
    dead_jobs = []  # type: List[Dict[str, Any]]
    killed_jobs = []  # type: List[str]
    running_jobs = []  # type: List[str]
    done_jobs = []  # type: List[str]
    unknown_jobs = []  # type: List[str]

    for jid in job_ids:
        st = statuses.get(jid, {}) or {}
        state = st.get("state", "unknown")
        if state == "failed":
            failed_jobs.append({"job_id": jid, "exit_code": st.get("exit_code"), "error_tail": (st.get("error_tail") or "")[-1200:]})
        elif state == "running" and st.get("live_verified") is False:
            dead_jobs.append({"job_id": jid, "pid": st.get("pid")})
        elif state == "running":
            running_jobs.append(jid)
        elif state == "done":
            done_jobs.append(jid)
        elif state == "killed":
            killed_jobs.append(jid)
        else:
            unknown_jobs.append(jid)

    counts = {
        "running": len(running_jobs),
        "done": len(done_jobs),
        "failed": len(failed_jobs),
        "dead": len(dead_jobs),
        "killed": len(killed_jobs),
        "unknown": len(unknown_jobs),
        "queued": len(queued),
    }

    def make(event_name: str, rc: int) -> Tuple[int, Dict[str, Any]]:
        return (
            rc,
            {
                "event": event_name,
                "exit_code": rc,
                "run_id": data.get("run_id"),
                "run_dir": data.get("run_dir"),
                "counts": counts,
                "failed_jobs": failed_jobs,
                "dead_jobs": dead_jobs,
                "running_jobs": running_jobs,
                "done_jobs": done_jobs,
                "killed_jobs": killed_jobs,
                "queued_count": len(queued),
            },
        )

    if notify_on == "any_fail_or_done" and (failed_jobs or dead_jobs):
        return make("failed" if failed_jobs else "dead", 2)

    if not running_jobs and not unknown_jobs:
        if len(queued) > 0:
            return make("queued_idle", 4)
        if len(jobs) > 0 or len(statuses) > 0:
            if failed_jobs or dead_jobs:
                return make("failed" if failed_jobs else "dead", 2)
            if killed_jobs and not done_jobs:
                return make("killed", 3)
            return make("done", 0)
    return None


NAN_LINE_RE = re.compile(
    r"((?:\b|\w_)loss\b[^a-zA-Z0-9\n]{0,8}\b(nan|inf|-inf)\b|"
    r"\b(loss\s+is\s+nan|nan\s+loss|inf\s+loss|nan\s+detected|grad(?:\w*|\s+norm)\s*(?:is\s+|=\s*|:\s*)(?:nan|inf|-inf))\b)",
    re.IGNORECASE,
)


def count_nan_divergence_lines(tail_lines: List[str]) -> int:
    """Count lines in recent log tail indicating unambiguous numeric NaN/Inf loss collapse."""
    return sum(1 for ln in tail_lines if NAN_LINE_RE.search(ln or ""))


def probe_running_job_health(
    server_cfg: Dict[str, Any],
    ssh_options: Dict[str, Any],
    job_dir: str,
    gpus: List[Any],
    pid: Optional[int],
    local_mode: bool = False,
) -> Dict[str, Any]:
    """Lightweight 0-token health probe on a running GPU job (log/dir mtime, GPU util, NaN tail, ps)."""
    gpu_ids = ",".join(str(g) for g in (gpus or []))
    remote_py = (
        "import json,os,subprocess,sys,time\n"
        "job_dir,gpu_csv,pid_s=sys.argv[1],sys.argv[2],sys.argv[3]\n"
        "now=time.time()\n"
        "newest_mtime=0.0\n"
        "if os.path.isdir(job_dir):\n"
        "  for root,_,files in os.walk(job_dir):\n"
        "    for fn in files:\n"
        "      p=os.path.join(root,fn)\n"
        "      try:\n"
        "        mt=os.path.getmtime(p)\n"
        "        if mt>newest_mtime: newest_mtime=mt\n"
        "      except Exception: pass\n"
        "age=int(max(0,now-newest_mtime)) if newest_mtime>0 else None\n"
        "tail=[]\n"
        "log_p=os.path.join(job_dir,'output.log')\n"
        "if os.path.isfile(log_p):\n"
        "  try:\n"
        "    with open(log_p,'r',encoding='utf-8',errors='replace') as f:\n"
        "      f.seek(0,os.SEEK_END)\n"
        "      sz=f.tell()\n"
        "      f.seek(max(0,sz-16384))\n"
        "      tail=f.read().splitlines()[-30:]\n"
        "  except Exception: pass\n"
        "max_util=None\n"
        "gpu_mem=None\n"
        "if gpu_csv:\n"
        "  try:\n"
        "    out=subprocess.check_output(['nvidia-smi','--id='+gpu_csv,'--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],stderr=subprocess.DEVNULL,universal_newlines=True,timeout=8)\n"
        "    utils=[]; mems=[]\n"
        "    for ln in out.splitlines():\n"
        "      parts=[x.strip() for x in ln.split(',')]\n"
        "      if len(parts)>=2:\n"
        "        utils.append(float(parts[0])); mems.append(float(parts[1]))\n"
        "    if utils: max_util=max(utils); gpu_mem=max(mems)\n"
        "  except Exception: pass\n"
        "ps_snap=''\n"
        "if pid_s and pid_s.isdigit():\n"
        "  try:\n"
        "    ps_snap=subprocess.check_output(['ps','-o','pid,ppid,pcpu,stat,etime,comm','--pid',pid_s,'--ppid',pid_s],stderr=subprocess.DEVNULL,universal_newlines=True,timeout=5).strip()\n"
        "  except Exception: pass\n"
        "print(json.dumps({'age_sec':age,'max_gpu_util':max_util,'max_gpu_mem_mib':gpu_mem,'tail_lines':tail,'ps_snapshot':ps_snap}))\n"
    )
    py_cmd = "python3 -c {} {} {} {}".format(
        shlex.quote(remote_py),
        shlex.quote(job_dir),
        shlex.quote(gpu_ids),
        shlex.quote(str(pid or "")),
    )
    try:
        if local_mode:
            proc = run_cmd(["bash", "-lc", py_cmd], timeout=20)
        else:
            ssh_cmd = build_ssh_cmd(server_cfg, py_cmd, ssh_options)
            proc = run_cmd(ssh_cmd, timeout=20)
        if proc.returncode != 0:
            return {"ok": False, "error": proc.stderr.strip()}
        res = parse_json_safe(proc.stdout)
        res["ok"] = True
        return res
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def evaluate_watchdog_anomaly(
    run_id: str,
    job_id: str,
    health: Dict[str, Any],
    stall_strikes: Dict[str, int],
    stall_minutes: int,
    stall_confirm_polls: int,
    nan_kill_lines: int,
) -> Optional[Dict[str, Any]]:
    """Pure decision logic for dual-signal stall/hang & silent NaN early-kill (zero false kills)."""
    if not health.get("ok"):
        return None
    key = "{}::{}".format(run_id, job_id)
    tail_lines = health.get("tail_lines") or []

    # 1. Silent NaN/Inf divergence check (strict regex on recent tail; never kills slow/grokking runs)
    if nan_kill_lines > 0:
        nan_hits = count_nan_divergence_lines(tail_lines)
        if nan_hits >= nan_kill_lines:
            stall_strikes.pop(key, None)
            return {
                "event": "nan_divergence",
                "job_id": job_id,
                "nan_hits": nan_hits,
                "tail_lines": tail_lines[-20:],
            }

    # 2. Dual-signal Stall/Hang check: MUST have BOTH silent job_dir AND idle GPU (~0%) for N consecutive polls
    if stall_minutes > 0:
        age_sec = health.get("age_sec")
        max_util = health.get("max_gpu_util")
        silent = isinstance(age_sec, (int, float)) and age_sec >= stall_minutes * 60
        gpu_idle = isinstance(max_util, (int, float)) and max_util <= 2.0
        if silent and gpu_idle:
            strikes = int(stall_strikes.get(key, 0)) + 1
            stall_strikes[key] = strikes
            if strikes >= max(1, int(stall_confirm_polls)):
                stall_strikes.pop(key, None)
                return {
                    "event": "stalled",
                    "job_id": job_id,
                    "silent_minutes": round(float(age_sec) / 60.0, 1),
                    "max_gpu_util": max_util,
                    "max_gpu_mem_mib": health.get("max_gpu_mem_mib"),
                    "ps_snapshot": health.get("ps_snapshot", ""),
                    "tail_lines": tail_lines[-25:],
                }
        else:
            # Healthy activity (either fresh log/ckpt write OR active GPU compute) resets stall counter immediately!
            stall_strikes.pop(key, None)
    return None


def poll_any_active_run(
    active_runs: List[str],
    repaired_runs: Dict[str, int],
    rgo_script: str,
    args: argparse.Namespace,
    deadline_ts: Optional[float] = None,
) -> Tuple[str, str, int, Dict[str, Any], str]:
    """Wait (0 LLM tokens) across 1 or N concurrent runs with stall, silent-NaN & deadline watchdogs."""
    watchdog_enabled = (int(args.stall_minutes) > 0) or (int(args.nan_kill_lines) > 0)

    if len(active_runs) == 1 and not watchdog_enabled:
        rid = active_runs[0]
        notify_mode = "all_finished" if int(repaired_runs.get(rid, 0)) > 0 else "any_fail_or_done"
        if deadline_ts is not None and time.time() >= deadline_ts:
            ev = {"event": "budget_reached", "run_id": rid}
            return rid, notify_mode, 0, ev, json.dumps(ev)
        wait_args = [
            "wait",
            "--run-id",
            rid,
            "--poll-interval",
            str(args.poll_interval),
            "--notify-on",
            notify_mode,
            "--format",
            "json",
        ]
        if deadline_ts is not None:
            rem_hours = max((deadline_ts - time.time()) / 3600.0, 0.001)
            wait_args.extend(["--max-wait-hours", "{:.6f}".format(rem_hours)])
        if args.server:
            wait_args.extend(["--server", args.server])
        res = run_rgo(rgo_script, wait_args, config_path=args.config)
        parsed = parse_json_safe(res.stdout)
        if deadline_ts is not None and time.time() >= deadline_ts and (
            res.returncode == 124 or parsed.get("event") == "timeout"
        ):
            ev = {"event": "budget_reached", "run_id": rid}
            return rid, notify_mode, 0, ev, json.dumps(ev)
        return rid, notify_mode, res.returncode, parsed, (res.stdout or res.stderr)

    # Always load cluster config so cross-server jobs (e.g. control host monitoring peer GPU nodes)
    # get accurate per-server GPU utilization over SSH, while same-host jobs probe locally!
    server_map = {}  # type: Dict[str, Dict[str, Any]]
    ssh_options = {}  # type: Dict[str, Any]
    known_nas_roots = []  # type: List[str]
    if watchdog_enabled:
        try:
            cfg = load_cluster_config(args.config)
            server_map = {str(s["name"]): s for s in cfg.get("servers", [])}
            ssh_options = cfg.get("ssh_options", {})
            if cfg.get("nas_root"):
                known_nas_roots.append(str(cfg["nas_root"]))
            for s in cfg.get("servers", []):
                if s.get("nas_root"):
                    known_nas_roots.append(str(s["nas_root"]))
        except Exception as exc:
            if not args.local:
                log_line("Warning: watchdog disabled (could not load cluster.json: {})".format(exc))
                watchdog_enabled = False

    stall_strikes = {}  # type: Dict[str, int]
    consecutive_errors = 0
    while True:
        if deadline_ts is not None and time.time() >= deadline_ts:
            ev = {"event": "budget_reached", "run_id": active_runs[0]}
            return active_runs[0], "any_fail_or_done", 0, ev, json.dumps(ev)
        any_poll_ok = False
        for rid in active_runs:
            notify_mode = "all_finished" if int(repaired_runs.get(rid, 0)) > 0 else "any_fail_or_done"
            st_args = ["status", "--run-id", rid, "--verify-live", "--format", "json"]
            if args.server:
                st_args.extend(["--server", args.server])
            res = run_rgo(rgo_script, st_args, config_path=args.config, timeout=60)
            if res.returncode != 0:
                err_txt = (res.stderr or res.stdout or "").strip()
                if "not found" in err_txt.lower() or "no manifest" in err_txt.lower():
                    return rid, notify_mode, 1, {"event": "invalid_run", "error": err_txt}, err_txt
                continue
            any_poll_ok = True
            data = parse_json_safe(res.stdout)
            evaluated = evaluate_status_payload(data, notify_on=notify_mode)
            if evaluated is not None:
                rc, ev = evaluated
                return rid, notify_mode, rc, ev, json.dumps(ev, indent=2)

            # Zero-token Stall/Hang + Silent NaN health watchdog on live running jobs
            if watchdog_enabled:
                manifest = data.get("manifest", {}) or {}
                statuses = data.get("statuses", {}) or {}
                job_meta = {j.get("job_id"): j for j in (manifest.get("jobs") or []) if j.get("job_id")}
                running_jids = [
                    jid
                    for jid, st in statuses.items()
                    if st.get("state") == "running" and st.get("live_verified") is not False
                ]
                for jid in running_jids:
                    st = statuses.get(jid, {})
                    jm = job_meta.get(jid, {})
                    srv_name = str(st.get("server") or jm.get("server") or "")
                    job_dir = str(jm.get("job_dir") or posixpath.join(str(data.get("run_dir") or ""), "jobs", jid))
                    gpus = st.get("gpus") if st.get("gpus") is not None else jm.get("gpus")
                    if not isinstance(gpus, list):
                        gpus = [gpus] if gpus is not None else []
                    srv_cfg = server_map.get(srv_name, {})
                    target_nas_root = str(srv_cfg.get("nas_root") or "")
                    if target_nas_root and known_nas_roots:
                        job_dir = remap_nas_path(job_dir, target_nas_root, known_nas_roots)
                    run_probe_locally = is_current_host(srv_cfg) if srv_cfg else bool(args.local)
                    if not run_probe_locally and not srv_cfg:
                        continue
                    health = probe_running_job_health(
                        srv_cfg,
                        ssh_options,
                        job_dir,
                        gpus,
                        st.get("pid"),
                        local_mode=run_probe_locally,
                    )
                    anomaly = evaluate_watchdog_anomaly(
                        rid,
                        jid,
                        health,
                        stall_strikes,
                        args.stall_minutes,
                        args.stall_confirm_polls,
                        args.nan_kill_lines,
                    )
                    if anomaly is not None:
                        log_line(
                            "WATCHDOG TRIGGERED ({}) on run={} job={}: killing stalled/diverged job surgically!".format(
                                anomaly["event"], rid, jid
                            )
                        )
                        # NOTE: `remote_gpu.py kill` resolves the target host from the run manifest and does NOT accept `--server`.
                        kill_args = ["kill", "--run-id", rid, "--job-id", jid]
                        k_res = run_rgo(rgo_script, kill_args, config_path=args.config, timeout=60)
                        kill_ok = k_res.returncode == 0
                        if not kill_ok:
                            log_line(
                                "WARNING: watchdog kill returned rc={} for run={} job={}: {}".format(
                                    k_res.returncode,
                                    rid,
                                    jid,
                                    (k_res.stderr or k_res.stdout or "").strip()[:300],
                                )
                            )
                        remaining_running = [x for x in running_jids if x != jid]
                        ev = {
                            "event": anomaly["event"],
                            "exit_code": 2,
                            "run_id": rid,
                            "server": srv_name,
                            "gpus": gpus,
                            "kill_ok": kill_ok,
                            "affected_job": anomaly,
                            "running_jobs": remaining_running,
                            "queued_count": len(manifest.get("queued_jobs") or []),
                        }
                        return rid, "any_fail_or_done", 2, ev, json.dumps(ev, indent=2)

        if not any_poll_ok:
            consecutive_errors += 1
            if consecutive_errors >= args.max_infra_errors:
                ev = {"event": "poll_error", "error": "All status polls failed."}
                return active_runs[0], "any_fail_or_done", 5, ev, json.dumps(ev)
        else:
            consecutive_errors = 0
        sleep_s = max(10, int(args.poll_interval))
        if deadline_ts is not None:
            rem = deadline_ts - time.time()
            if rem <= 0:
                ev = {"event": "budget_reached", "run_id": active_runs[0]}
                return active_runs[0], "any_fail_or_done", 0, ev, json.dumps(ev)
            sleep_s = min(sleep_s, max(1, int(rem)))
        time.sleep(sleep_s)


def count_active_gpus_across_runs(
    active_runs: List[str],
    rgo_script: str,
    args: argparse.Namespace,
) -> int:
    """Count total GPUs currently occupied by live running jobs across active_run_ids."""
    total = 0
    for rid in active_runs:
        st_args = ["status", "--run-id", rid, "--format", "json"]
        if getattr(args, "server", None):
            st_args.extend(["--server", args.server])
        try:
            res = run_rgo(rgo_script, st_args, config_path=getattr(args, "config", None), timeout=30)
            if res.returncode != 0:
                continue
            data = parse_json_safe(res.stdout)
            statuses = data.get("statuses", {}) or {}
            manifest_jobs = {
                j.get("job_id"): j
                for j in ((data.get("manifest") or {}).get("jobs") or [])
                if j.get("job_id")
            }
            counted = set()
            for jid, st in statuses.items():
                if st.get("state") == "running":
                    counted.add(jid)
                    gpus = st.get("gpus")
                    if gpus is None:
                        gpus = (manifest_jobs.get(jid) or {}).get("gpus")
                    if isinstance(gpus, list):
                        total += len(gpus)
                    elif isinstance(gpus, int) and gpus > 0:
                        total += gpus
                    else:
                        total += 1
            # Also count freshly dispatched manifest jobs whose status.json has not yet appeared on NAS
            for jid, jm in manifest_jobs.items():
                if jid not in statuses and jid not in counted:
                    gpus = jm.get("gpus")
                    if isinstance(gpus, list):
                        total += len(gpus)
                    elif isinstance(gpus, int) and gpus > 0:
                        total += gpus
                    else:
                        total += 1
        except Exception:
            continue
    return total


def sync_primary_run(runtime: Dict[str, Any]) -> None:
    """After retiring runs, do not let the legacy alias reinsert the completed run."""
    runs = runtime["active_run_ids"]
    runtime["active_run_id"] = runs[0] if runs else ""


def enforce_post_turn_guards(
    bridge: NASBridge,
    paths: Dict[str, str],
    rgo_script: str,
    args: argparse.Namespace,
    observed_active_gpus: Optional[int] = None,
) -> Tuple[bool, str]:
    """Harness-level deterministic kill-switch: verify eval SHA256 locks, Stage-B gates & GPU quota."""
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    runtime = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
    active_runs = list(runtime.get("active_run_ids", []))

    def kill_active(reason_phase: str, msg: str) -> Tuple[bool, str]:
        for rid in active_runs:
            if not args.dry_run:
                log_line("KILL-SWITCH: terminating unauthorized run_id={}".format(rid))
                run_rgo(rgo_script, ["kill", "--run-id", rid], config_path=args.config, timeout=60)
        runtime["phase"] = reason_phase
        runtime["active_run_ids"] = []
        runtime["block_reason"] = msg
        sync_primary_run(runtime)
        bridge.write_json_atomic(paths["runtime"], runtime)
        return False, msg

    # 1. Deterministic eval file SHA256 check
    eval_ok, eval_issues = verify_eval_locks(bridge, spec)
    if not eval_ok:
        return kill_active("BLOCKED_EVAL_TAMPER", "Eval lock violated: {}".format("; ".join(eval_issues)))

    # 2. Re-verify Stage-B gate for any active Stage-B non-baseline node
    nodes = tree.get("nodes", {})
    for nid in runtime.get("active_node_ids") or []:
        node = nodes.get(nid)
        if node and node.get("stage") == "B" and not node.get("is_baseline"):
            support_ref = node.get("supporting_stage_a_node") or nid
            passed, report = check_stage_b_gate(bridge, spec, tree, support_ref, allow_baseline=False)
            if not passed:
                return kill_active(
                    "BLOCKED_STAGE_B_GATE",
                    "Unauthorized Stage-B dispatch on '{}': {}".format(
                        nid, "; ".join(report.get("reasons", []))
                    ),
                )

    # 3. Hard user-specified GPU quota enforcement
    max_gpus = getattr(args, "max_gpus", None)
    if max_gpus is not None and int(max_gpus) > 0 and active_runs:
        used_gpus = (
            int(observed_active_gpus)
            if observed_active_gpus is not None
            else (0 if args.dry_run else count_active_gpus_across_runs(active_runs, rgo_script, args))
        )
        if used_gpus > int(max_gpus):
            return kill_active(
                "BLOCKED_GPU_QUOTA",
                "Dispatched jobs occupy {} GPUs, exceeding user-specified --max-gpus {}.".format(
                    used_gpus, int(max_gpus)
                ),
            )
    return True, "ok"


def sync_docs_if_enabled(
    bridge: NASBridge,
    paths: Dict[str, str],
    state_script: str,
    args: argparse.Namespace,
) -> None:
    spec = bridge.read_json(paths["spec"])
    tree = bridge.read_json(paths["tree"])
    render_all_docs(bridge, spec, tree)
    if args.sync_github:
        sync_cmd = [
            sys.executable,
            state_script,
            "sync-github",
            "--project-dir",
            args.project_dir,
            "--push",
        ]
        if getattr(args, "github_repo", None):
            sync_cmd.extend(["--github-repo", args.github_repo])
        if args.server:
            sync_cmd.extend(["--server", args.server])
        if args.config:
            sync_cmd.extend(["--config", args.config])
        if args.local:
            sync_cmd.append("--local")
        s_res = run_cmd(sync_cmd, timeout=120)
        log_line(
            "GitHub curated sync rc={}: {}".format(
                s_res.returncode, (s_res.stdout or s_res.stderr).strip()[:200]
            )
        )


def main() -> int:
    p = argparse.ArgumentParser(
        description="Event-driven 0-token CCF-A autoresearch daemon (multi-run NAS-persisted)."
    )
    p.add_argument("--project-dir", required=True, help="NAS project directory")
    p.add_argument(
        "--server",
        default=DEFAULT_CONTROL_SERVER if sys.platform == "darwin" else None,
        help="Control server from cluster.json (optional; defaults to $CCF_AR_CONTROL_SERVER or auto-picks a reachable 'codex'-tagged server on macOS).",
    )
    p.add_argument("--config", help="Optional cluster.json path")
    p.add_argument("--local", action="store_true", help="Force direct local NAS access")
    p.add_argument("--rgo-script", help="Path to remote_gpu.py")
    p.add_argument(
        "--codex-mode",
        choices=["local", "remote"],
        default="remote" if sys.platform == "darwin" else "local",
        help="Where Codex turns execute: defaults to 'local' on a Linux server with NAS mounted, "
             "or 'remote' (delegated to a remote Linux control host via codex-remote) when invoked from macOS.",
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    routing = p.add_mutually_exclusive_group(required=True)
    routing.add_argument(
        "--profile",
        choices=list(PROFILES),
        help="REQUIRED (unless --reasoning-effort is explicitly set): User-selected reasoning tier "
             "('economy' | 'balanced' | 'research-max'). Ask the user before launching!",
    )
    routing.add_argument(
        "--reasoning-effort",
        help="Alternative to --profile: explicitly pin one uniform effort for all turns (empty string to inherit config.toml)",
    )
    p.add_argument("--final-review-only", action="store_true",
                   help="One advisory simulated panel on an idle project, then exit without dispatch")
    p.add_argument("--service-tier", default=DEFAULT_TIER)
    p.add_argument(
        "--max-gpus",
        type=int,
        default=None,
        help="REQUIRED (except --final-review-only): Explicit max concurrent GPUs allowed across active jobs.",
    )
    p.add_argument(
        "--max-waves",
        type=int,
        default=None,
        help="Explicit max autonomous research waves (must specify --max-waves and/or --max-hours).",
    )
    p.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="Explicit wall-clock duration cap in hours (must specify --max-hours and/or --max-waves).",
    )
    p.add_argument("--poll-interval", type=int, default=180, help="Zero-token wait poll interval in seconds")
    p.add_argument("--stall-minutes", type=int, default=25, help="Dual-signal hang threshold in minutes (0 disables stall watchdog)")
    p.add_argument("--stall-confirm-polls", type=int, default=2, help="Consecutive silent+GPU-idle polls required before killing stalled job")
    p.add_argument("--nan-kill-lines", type=int, default=5, help="NaN/Inf loss lines in last 30 log lines to trigger early kill (0 disables)")
    p.add_argument("--codex-timeout", type=int, default=1800, help="Per-turn Codex timeout in seconds")
    p.add_argument("--max-codex-retries", type=int, default=1, help="Automatic retries if a Codex turn times out or exits non-zero")
    p.add_argument(
        "--pause-on-failure",
        action="store_true",
        help="Conservative mode: run read-only diagnosis and pause for user approval instead of automatic bounded self-healing repair",
    )
    p.add_argument("--approved-repair-run", action="append", default=[], metavar="RUN_ID",
                   help="Explicitly authorize repairing a specific failed run when --pause-on-failure is enabled")
    p.add_argument("--max-repairs-per-run", type=int, default=2, help="Auto-repair circuit breaker per run_id")
    p.add_argument("--max-infra-errors", type=int, default=3, help="Consecutive SSH/infra failure circuit breaker")
    p.add_argument("--github-repo", default="", help="User-confirmed target GitHub repo (owner/repo or URL; required when --sync-github is set unless already saved in spec.json)")
    p.add_argument("--sync-github", action="store_true", help="Auto-commit & push curated research/*.md to tracking branch")
    p.add_argument("--strict-mission", action="store_true", help="Treat Mission Charter Yellow quality warnings as blocking errors at startup")
    p.add_argument("--dry-run", action="store_true", help="Validate state and print orchestration steps without executing")
    args = p.parse_args()
    efforts = PROFILES.get(args.profile, {})

    # Hard requirement: user MUST explicitly specify BOTH GPU cap AND duration/wave budget (unless read-only --final-review-only)!
    has_waves = args.max_waves is not None and int(args.max_waves) > 0
    has_hours = args.max_hours is not None and float(args.max_hours) > 0.0
    if not args.final_review_only:
        if args.max_gpus is None or int(args.max_gpus) <= 0:
            print(
                "ERROR: --max-gpus must be a positive integer explicitly specified by the user.",
                file=sys.stderr,
            )
            return 2
        if not has_waves and not has_hours:
            print(
                "ERROR: Explicit budget required. You MUST specify --max-waves <N> and/or --max-hours <H> "
                "(ask the user before launching; do not invent silent defaults).",
                file=sys.stderr,
            )
            return 2
    elif args.max_gpus is None:
        args.max_gpus = 0

    rgo_script = resolve_rgo_script(args.rgo_script)
    local_state_script = os.path.join(SCRIPT_DIR, "research_state.py")

    bridge = NASBridge(
        args.project_dir,
        server=args.server,
        config_path=args.config,
        force_local=args.local,
    )
    paths = ar_paths(bridge)
    spec = bridge.read_json(paths["spec"])
    repo_dir = spec.get("repo_dir", bridge.join("repo"))

    # Mandatory Mission Charter Gate (1A/2A/3A/4A): Red blockers halt startup; Yellow warnings print prominently
    if not args.final_review_only:
        if not bridge.isfile(paths["mission"]):
            print(
                "ERROR: Missing Mission Charter at {mp}.\n"
                "Draft, validate, and discuss mission.md with the user first, then persist it via:\n"
                "  python3 scripts/research_state.py validate-mission --mission-file - --project-dir {pd} --write-to-nas".format(
                    mp=paths["mission"], pd=shlex.quote(args.project_dir)
                ),
                file=sys.stderr,
            )
            return 2
        mission_text = bridge.read_text(paths["mission"])
        m_res = validate_mission_text(
            mission_text,
            bridge=bridge,
            offline=False,
            strict=args.strict_mission,
            daemon_args=args,
            spec=spec,
        )
        if not m_res["ok"]:
            print(format_mission_report(m_res), file=sys.stderr)
            print(
                "\nBLOCKED: Mission Charter failed validation. Fix all Red blockers "
                "(and Yellow warnings if --strict-mission is enabled) before launching.",
                file=sys.stderr,
            )
            return 2
        if m_res["yellow"]:
            log_line(
                "Mission Charter passed with {} Yellow warning(s) (continuing; pass --strict-mission to block on warnings):".format(
                    m_res["yellow_count"]
                )
            )
            for w in m_res["yellow"]:
                log_line("  [YELLOW][{}] {} -> {}".format(w["field"], w["message"], w["suggestion"]))
        else:
            log_line("Mission Charter validated cleanly (0 red, 0 yellow, live NAS pre-flight OK).")

    # Require explicit GitHub repo confirmation whenever --sync-github is enabled
    effective_gh_repo = (args.github_repo or spec.get("github_repo") or "").strip()
    if args.sync_github:
        if not effective_gh_repo or effective_gh_repo.lower() in ("none", "local", "local-only"):
            print(
                "ERROR: --sync-github requires an explicitly confirmed target GitHub repo. "
                "Ask the user which GitHub repo to store curated experiments/docs in and pass "
                "--github-repo <owner/repo|url> (or set it during `research_state.py init`).",
                file=sys.stderr,
            )
            return 2
        if not (args.dry_run or args.final_review_only) and args.github_repo and args.github_repo.strip() != spec.get("github_repo", ""):
            spec["github_repo"] = args.github_repo.strip()
            bridge.write_json_atomic(paths["spec"], spec)

    rt_paths = prepare_runtime_paths(bridge, paths, rgo_script, args)
    start_ts = time.time()

    log_line(
        "Started daemon | storage={} | codex_mode={} | profile={} | max_gpus={} | max_waves={} | max_hours={} | github={} | project={}".format(
            "ssh-nas" if bridge.is_remote else "direct-nas",
            args.codex_mode,
            args.profile or ("fixed:" + str(args.reasoning_effort)),
            args.max_gpus,
            args.max_waves if has_waves else "unlimited(time-capped)",
            args.max_hours if has_hours else "unlimited(wave-capped)",
            effective_gh_repo if args.sync_github else "(sync-off)",
            args.project_dir,
        )
    )

    def turn(stage, role, number, prompt):
        effort = efforts.get(stage, args.reasoning_effort)
        label = "profile={} model={} tier={} role={} stage={} effort={}".format(
            args.profile or "fixed",
            args.model or "inherit",
            args.service_tier or "standard",
            role,
            stage,
            effort or "inherit",
        )
        remaining = args.codex_timeout
        if has_hours:
            seconds = int(start_ts + args.max_hours * 3600 - time.time())
            if seconds <= 0:
                log_line("Time budget exhausted before " + role)
                return 124, "", "Time budget exhausted"
            remaining = min(remaining, seconds)
        log_line(label)
        # Ensure codex workdir exists on NAS (fall back to project_dir on Wave 0 if repo_dir isn't created yet)
        codex_cwd = repo_dir if (args.dry_run or bridge.exists(repo_dir)) else args.project_dir
        # Repair retries are governed by --max-repairs-per-run; never double-burn a timed-out repair turn!
        retries_allowed = 0 if (stage == "debug" or role == "repair") else args.max_codex_retries
        rc, out, err = invoke_codex_turn(
            prompt, codex_cwd, args.codex_mode, rgo_script, args.model, effort, args.service_tier,
            config_path=args.config, server=args.server, dry_run=args.dry_run,
            timeout=remaining, max_retries=retries_allowed,
        )
        if not args.dry_run:
            save_turn_log_on_nas(bridge, paths, number, role, rc, out, label + "\n" + err)
        return rc, out, err

    def advisory(
        stages,
        number,
        previous,
        runs,
        frontier_exhausted=False,
        reserve_count=0,
        dest_override=None,
        mission_digest="",
        summary_text="",
    ):
        role = "-".join(stages)
        path = dest_override or posixpath.join(
            paths["root"],
            "runtime",
            "notes",
            "wave-{:03d}-{}-{}.md".format(number, role, uuid.uuid4().hex[:12]),
        )
        if not args.dry_run:
            bridge.mkdir_p(posixpath.dirname(path))
        prompt = advisory_prompt(
            stages, rt_paths, args.project_dir, number, args.max_gpus,
            previous, path, runs,
            frontier_exhausted=frontier_exhausted,
            reserve_count=reserve_count,
            mission_digest=mission_digest,
            summary_text=summary_text,
        )
        rc, out, err = turn(stages[0], role, number, prompt)
        if rc:
            log_line("{} failed rc={}: {}".format(role, rc, err[:300]))
            return rc, path, ""
        if args.dry_run:
            note = "[dry-run]"
        else:
            note = bridge.read_text(path, default="").strip()
            # Mac SSH-to-NAS resilience: if Codex returned the concise note on stdout instead of manually SSH-writing,
            # strip any leading `codex-remote` transport header and persist atomically onto NAS via NASBridge!
            if not note and (out or "").strip():
                cleaned_lines = (out or "").strip().splitlines()
                if cleaned_lines and cleaned_lines[0].startswith("Server:") and "NAS Log:" in cleaned_lines[0]:
                    cleaned_lines = cleaned_lines[1:]
                note = "\n".join(cleaned_lines).strip()
                if note:
                    bridge.write_text_atomic(path, note + "\n")
                    log_line("Persisted {} stdout note atomically to NAS: {}".format(role, path))
        if not note:
            log_line("Missing {} note at {}. Stopping before dispatch.".format(role, path))
            return 1, path, ""
        log_line("{} note: {}".format(role, path))
        return 0, path, note

    if args.final_review_only:
        state = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
        if state["active_run_ids"] or state.get("phase") in ("REPAIRING", "BUILDING"):
            log_line("Final review requires an idle project.")
            return 3
        wave_num = int(state.get("wave", 0))
        review_dest = posixpath.join(
            paths["reviews"], "final-multi-review-wave-{:03d}.md".format(wave_num)
        )
        final_tree = bridge.read_json(paths["tree"])
        rc, final_path, _ = advisory(
            ["final"],
            wave_num,
            [],
            state["completed_wave_runs"],
            dest_override=review_dest,
            mission_digest=build_mission_digest(bridge, paths),
            summary_text=format_summary_text(bridge, spec, final_tree, runtime=state, show_reserve=True, journal_tail_lines=25),
        )
        if rc == 0:
            log_line("Final simulated multi-reviewer report saved on NAS: {}".format(final_path))
        return rc

    waves_executed = 0
    while (not has_waves) or (waves_executed < int(args.max_waves)):
        if has_hours and (time.time() - start_ts) >= float(args.max_hours) * 3600.0:
            log_line("Reached --max-hours={}. Pausing cleanly.".format(args.max_hours))
            break

        runtime = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
        wave = int(runtime.get("wave", 0))
        active_runs = list(runtime.get("active_run_ids", []))
        phase = str(runtime.get("phase") or "IDLE")
        infra_errs = int(runtime.get("consecutive_infra_errors", 0))

        if phase.startswith("BLOCKED"):
            log_line(
                "Runtime phase is {} ({}). Waiting for human review.".format(
                    phase, runtime.get("block_reason", "")
                )
            )
            return 3
        if phase == "REFRAME_ALERT":
            log_line(
                "DISCOVERY ALERT (REFRAME) active on node '{}': {}. Pausing for human strategic review.".format(
                    runtime.get("reframe_node_id", "?"),
                    runtime.get("reframe_rationale", ""),
                )
            )
            return 0

        # --- PHASE A: ZERO-TOKEN WAIT ACROSS ALL CONCURRENT `active_run_ids` ---
        if active_runs:
            log_line("Entering 0-token monitoring for active_run_ids={}".format(active_runs))
            if args.dry_run:
                log_line("[DRY-RUN] would monitor active_run_ids={}".format(active_runs))
                return 0

            repairs = runtime.setdefault("node_repair_counts", {})
            deadline_ts = (start_ts + float(args.max_hours) * 3600.0) if has_hours else None
            current_rid, notify_mode, w_rc, w_json, w_raw = poll_any_active_run(
                active_runs, repairs, rgo_script, args, deadline_ts=deadline_ts
            )
            siblings = [r for r in active_runs if r != current_rid]
            event = str(w_json.get("event") or "")
            log_line(
                "Monitor returned rc={} event='{}' notify_mode={} for run={}".format(
                    w_rc, event, notify_mode, current_rid
                )
            )

            if event == "budget_reached":
                log_line(
                    "Reached --max-hours={} while monitoring active_run_ids={}. "
                    "Leaving remote GPU jobs running in tmux; restart daemon later to collect results.".format(
                        args.max_hours, active_runs
                    )
                )
                break

            if w_rc == 4 or event == "queued_idle":
                max_gpus_cap = int(getattr(args, "max_gpus", 0) or 0)
                if max_gpus_cap > 0 and len(active_runs) > 1:
                    used_gpus = count_active_gpus_across_runs(active_runs, rgo_script, args)
                    if used_gpus >= max_gpus_cap:
                        sleep_s = max(15, int(args.poll_interval))
                        if deadline_ts is not None:
                            rem = int(deadline_ts - time.time())
                            if rem <= 0:
                                log_line("Reached --max-hours={} while queued jobs awaited GPU quota. Pausing cleanly.".format(args.max_hours))
                                break
                            sleep_s = min(sleep_s, max(1, rem))
                        log_line(
                            "Queued run {} waiting: active sibling runs already occupy {}/{} GPUs; sleeping {}s.".format(
                                current_rid, used_gpus, max_gpus_cap, sleep_s
                            )
                        )
                        time.sleep(sleep_s)
                        continue

                log_line("Auto-draining queued jobs via remote_gpu.py dispatch --resume-run (0 tokens)")
                d_res = run_rgo(
                    rgo_script,
                    ["dispatch", "--resume-run", current_rid],
                    config_path=args.config,
                    timeout=180,
                )
                if d_res.returncode != 0:
                    log_line("Resume-run failed: {}".format(d_res.stderr.strip()))
                    infra_errs += 1
                    runtime["consecutive_infra_errors"] = infra_errs
                    bridge.write_json_atomic(paths["runtime"], runtime)
                    if infra_errs >= args.max_infra_errors:
                        log_line("Exceeded --max-infra-errors. Stopping daemon.")
                        return 5
                    time.sleep(30)
                else:
                    d_json = parse_json_safe(d_res.stdout)
                    launched_list = d_json.get("launched") or []
                    if not launched_list:
                        sleep_s = max(30, int(args.poll_interval))
                        if deadline_ts is not None:
                            rem = int(deadline_ts - time.time())
                            if rem <= 0:
                                log_line("Reached --max-hours={} while waiting for idle GPUs. Pausing cleanly.".format(args.max_hours))
                                break
                            sleep_s = min(sleep_s, max(1, rem))
                        log_line(
                            "No idle GPUs available yet for queued run {}; sleeping {}s before retrying.".format(
                                current_rid, sleep_s
                            )
                        )
                        time.sleep(sleep_s)
                    else:
                        time.sleep(5)
                continue

            if w_rc == 3 or event == "killed":
                log_line("Run {} was manually killed. Pausing daemon cleanly.".format(current_rid))
                runtime["phase"] = "PAUSED_KILLED"
                runtime["active_run_ids"] = siblings
                sync_primary_run(runtime)
                bridge.write_json_atomic(paths["runtime"], runtime)
                return 0

            if w_rc in (5, 124) or event in ("poll_error", "timeout"):
                infra_errs += 1
                runtime["consecutive_infra_errors"] = infra_errs
                bridge.write_json_atomic(paths["runtime"], runtime)
                log_line("Poll/timeout error ({}/{}).".format(infra_errs, args.max_infra_errors))
                if infra_errs >= args.max_infra_errors:
                    log_line("Circuit breaker tripped on consecutive infra errors.")
                    return 5
                time.sleep(60)
                continue

            if w_rc == 2 or event in ("failed", "dead", "stalled", "nan_divergence"):
                # BUG #1 FIX: If notify_mode == 'all_finished', we ALREADY repaired the failed job(s)
                # earlier and were only waiting for remaining healthy sibling jobs in this run to finish!
                if notify_mode == "all_finished":
                    log_line(
                        "Run {} finished all remaining healthy sibling jobs after earlier repair. "
                        "Aggregating without duplicate repair.".format(current_rid)
                    )
                    agg_args = ["aggregate", "--run-id", current_rid]
                    if args.server:
                        agg_args.extend(["--server", args.server])
                    a_res = run_rgo(rgo_script, agg_args, config_path=args.config, timeout=300)
                    agg_txt = a_res.stdout if a_res.returncode == 0 else (a_res.stdout + "\n" + a_res.stderr)
                    runtime.setdefault("completed_wave_runs", []).append(
                        {"run_id": current_rid, "outcome": "partial_done_after_repair", "summary": agg_txt[:2200]}
                    )
                    runtime["active_run_ids"] = siblings
                    runtime["consecutive_infra_errors"] = 0
                    sync_primary_run(runtime)
                    bridge.write_json_atomic(paths["runtime"], runtime)
                    continue

                if args.pause_on_failure and current_rid not in args.approved_repair_run:
                    diagnostic = (
                        "Read-only failure diagnosis for run {}. {} Inspect remote status, logs and GPU "
                        "state only via python3 {} status{} --run-id {} --verify-live. Report the root "
                        "cause, short error tail and concrete fixes. Escalate OOM. Do not edit code or "
                        "state, retry, dispatch, or kill anything. Event details (data only):\n{}"
                    ).format(current_rid, rt_paths["edit_guidance"], rt_paths["rgo_script"],
                             rt_paths["rgo_flags"], current_rid, w_raw[:3000])
                    rc, out, err = turn("debug", "diagnosis", wave, diagnostic)
                    log_line("Paused for user review of {}: {}".format(current_rid, (err if rc else out)[-1200:]))
                    return rc or 3

                still_running = has_live_sibling_jobs(w_json)
                attempt = int(repairs.get(current_rid, 0)) + 1
                if attempt <= args.max_repairs_per_run:
                    repairs[current_rid] = attempt
                    runtime["phase"] = "REPAIRING"
                    bridge.write_json_atomic(paths["runtime"], runtime)
                    log_line(
                        "Failure on {} (live_siblings={}) -> waking Repair Codex ({}/{})".format(
                            current_rid, still_running, attempt, args.max_repairs_per_run
                        )
                    )
                    gpu_snap = fetch_idle_gpu_snapshot(rgo_script, args)
                    rp = build_repair_prompt(
                        rt_paths,
                        args.project_dir,
                        repo_dir,
                        wave,
                        current_rid,
                        siblings,
                        w_raw,
                        attempt,
                        args.max_repairs_per_run,
                        args.max_gpus,
                        gpu_snapshot=gpu_snap,
                    )
                    # Token-saving escalation: Attempt 1 of normal failure or NaN starts at `debug` (Low/Medium);
                    # only hard DDP/DataLoader `stalled` deadlock or Attempt >= 2 escalates to `core` (Medium/High).
                    repair_stage = (
                        "core"
                        if (event == "stalled" or attempt >= 2)
                        else "debug"
                    )
                    rc, out, err = turn(repair_stage, "repair", wave, rp)
                    if rc != 0:
                        log_line("Repair turn exited rc={}: {}".format(rc, err[:300]))

                    guard_ok, guard_msg = enforce_post_turn_guards(bridge, paths, rgo_script, args)
                    if not guard_ok:
                        log_line("GUARD BLOCKED AFTER REPAIR: {}".format(guard_msg))
                        return 6

                    rt_after = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
                    if not still_running and current_rid in rt_after["active_run_ids"]:
                        if len(rt_after["active_run_ids"]) > 1:
                            rt_after["active_run_ids"] = [
                                r for r in rt_after["active_run_ids"] if r != current_rid
                            ]
                            sync_primary_run(rt_after)
                            bridge.write_json_atomic(paths["runtime"], rt_after)
                        elif event in ("stalled", "nan_divergence"):
                            # Watchdog killed the sole job and repair did not spawn a replacement;
                            # retire it to completed_wave_runs so Critic handles it cleanly instead of PAUSED_KILLED.
                            rt_after.setdefault("completed_wave_runs", []).append(
                                {"run_id": current_rid, "outcome": event, "summary": w_raw[:2000]}
                            )
                            rt_after["active_run_ids"] = []
                            sync_primary_run(rt_after)
                            bridge.write_json_atomic(paths["runtime"], rt_after)
                    continue
                else:
                    log_line(
                        "Repair budget exhausted ({}) for run {}. Aggregating partial outputs and retiring run_id.".format(
                            args.max_repairs_per_run, current_rid
                        )
                    )
                    agg_args = ["aggregate", "--run-id", current_rid]
                    if args.server:
                        agg_args.extend(["--server", args.server])
                    a_res = run_rgo(rgo_script, agg_args, config_path=args.config, timeout=300)
                    summary_txt = (
                        a_res.stdout
                        if a_res.returncode == 0
                        else "Failed run {}:\n{}".format(current_rid, w_raw[:1600])
                    )
                    runtime.setdefault("completed_wave_runs", []).append(
                        {"run_id": current_rid, "outcome": "failed_partial", "summary": summary_txt[:2200]}
                    )
                    runtime["active_run_ids"] = siblings
                    sync_primary_run(runtime)
                    bridge.write_json_atomic(paths["runtime"], runtime)
                    continue

            if w_rc == 0 or event == "done":
                log_line("Run {} DONE! Running 0-token remote aggregate...".format(current_rid))
                agg_args = ["aggregate", "--run-id", current_rid]
                if args.server:
                    agg_args.extend(["--server", args.server])
                a_res = run_rgo(rgo_script, agg_args, config_path=args.config, timeout=300)
                agg_txt = a_res.stdout if a_res.returncode == 0 else (a_res.stdout + "\n" + a_res.stderr)
                runtime.setdefault("completed_wave_runs", []).append(
                    {"run_id": current_rid, "outcome": "done", "summary": agg_txt[:2200]}
                )
                runtime["active_run_ids"] = siblings
                runtime["consecutive_infra_errors"] = 0
                sync_primary_run(runtime)
                bridge.write_json_atomic(paths["runtime"], runtime)
                continue

            # Explicit handling for rc == 1 (invalid/missing run_id) or any unexpected wait return code
            log_line(
                "Unexpected monitor rc={} for run {}: {}".format(
                    w_rc, current_rid, w_raw.strip()[:300]
                )
            )
            infra_errs += 1
            runtime["consecutive_infra_errors"] = infra_errs
            if w_rc == 1:
                runtime["phase"] = "BLOCKED_INVALID_RUN"
                runtime["block_reason"] = "Invalid/missing run_id '{}': {}".format(
                    current_rid, w_raw.strip()[:300]
                )
                bridge.write_json_atomic(paths["runtime"], runtime)
                return 1
            bridge.write_json_atomic(paths["runtime"], runtime)
            if infra_errs >= args.max_infra_errors:
                return 5
            time.sleep(30)
            continue

        # All runs in the current wave are now complete!
        completed_runs = list(runtime.get("completed_wave_runs", []))
        active_node_ids = list(runtime.get("active_node_ids", []))
        mission_digest = build_mission_digest(bridge, paths)
        eval_ok, eval_issues = verify_eval_locks(bridge, spec)
        if not eval_ok:
            log_line("EVAL LOCK VIOLATED BEFORE CRITIC: {}".format("; ".join(eval_issues)))
            runtime["phase"] = "BLOCKED_EVAL_TAMPER"
            runtime["block_reason"] = "; ".join(eval_issues)
            bridge.write_json_atomic(paths["runtime"], runtime)
            return 6
        eval_status_str = "VERIFIED OK (0-token SHA256 check passed before Wave {:03d})".format(wave + 1)

        # --- PHASE B: 0-TOKEN AUTO-INGEST + SINGLE TIERED CRITIC (NO DUPLICATE `analysis` TURN!) ---
        next_wave = wave + 1
        ingested_node_ids = []  # type: List[str]
        evidence_packet = ""
        has_unmatched = False
        if completed_runs:
            ingested_node_ids, evidence_packet, has_unmatched = auto_ingest_completed_runs(
                bridge, paths, spec, rgo_script, args, completed_runs, active_node_ids
            )
            if ingested_node_ids:
                log_line("0-token auto-ingested node results into tree.json: {}".format(ingested_node_ids))

        tree = bridge.read_json(paths["tree"])
        already_reviewed_wave = any(
            int(r.get("wave", -1)) == next_wave for r in tree.get("reviews", [])
        )
        has_unreviewed_result = any(
            (not n.get("is_baseline"))
            and n.get("status") in ("completed", "keep", "discard", "crash", "milestone")
            and not n.get("critic_verdict")
            for n in tree.get("nodes", {}).values()
        )
        # 0-Token Baseline Fast-Track: ONLY when a single Stage-A baseline node completed cleanly with valid
        # primary metric, ZERO unmatched jobs exist, and NO non-baseline nodes await review!
        nodes_map = tree.get("nodes", {}) or {}
        pk = spec.get("primary_metric", "primary_metric")
        baseline_fast_track = (
            bool(completed_runs)
            and not has_unmatched
            and len(ingested_node_ids) == 1
            and not has_unreviewed_result
            and not already_reviewed_wave
            and all(
                nodes_map.get(nid, {}).get("is_baseline")
                and nodes_map.get(nid, {}).get("stage") == "A"
                and nodes_map.get(nid, {}).get("status") == "completed"
                and (nodes_map.get(nid, {}).get("metrics") or {}).get(pk, (nodes_map.get(nid, {}).get("metrics") or {}).get("primary_metric")) is not None
                for nid in ingested_node_ids
            )
        )
        if baseline_fast_track and not args.dry_run:
            auto_rev = auto_record_baseline_review(bridge, paths, spec, tree, next_wave, ingested_node_ids[0])
            log_line(
                "0-TOKEN BASELINE FAST-TRACK (Wave {:03d}): recorded baseline `{}` ({}) & skipped Critic turn!".format(
                    next_wave, ingested_node_ids[0], auto_rev.get("rationale", "")
                )
            )
            rt_post_base = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
            rt_post_base["completed_wave_runs"] = []
            bridge.write_json_atomic(paths["runtime"], rt_post_base)
            tree = bridge.read_json(paths["tree"])
        elif (completed_runs or has_unreviewed_result) and not (already_reviewed_wave and not completed_runs):
            previous_reviews = len(tree.get("reviews", []))
            c_stage = choose_critic_stage(tree, ingested_node_ids, completed_runs) if args.profile else "critic"
            summary_for_critic = format_summary_text(
                bridge, spec, tree, runtime=runtime, show_reserve=False, journal_tail_lines=15
            )
            log_line(
                "Launching isolated single CRITIC turn (Wave {:03d}, stage={}, completed_runs={})...".format(
                    next_wave, c_stage, [r.get("run_id") for r in completed_runs]
                )
            )
            critic_prompt = build_critic_prompt(
                rt_paths,
                args.project_dir,
                next_wave,
                completed_runs,
                mission_digest=mission_digest,
                summary_text=summary_for_critic,
                eval_status=eval_status_str,
                evidence_packet=evidence_packet,
                critic_stage=c_stage,
            )
            rc, out, err = turn(c_stage, "critic", next_wave, critic_prompt)
            if rc != 0:
                log_line("CRITIC turn failed rc={}: {}".format(rc, err[:400]))
                return rc
            log_line("CRITIC turn complete ({} chars output).".format(len(out)))

            rt_post_critic = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
            if args.profile and not args.dry_run:
                tree = bridge.read_json(paths["tree"])
                current = [r for r in tree["reviews"][previous_reviews:] if r["wave"] == next_wave]
                if not current and rt_post_critic.get("phase") != "REFRAME_ALERT":
                    log_line("Missing new Critic verdict. Preserving completed runs and pausing.")
                    return 3
                # Ignore superseded directives if the daemon was restarted in this wave.
                tree["reviews"] = current
            if not args.dry_run:
                rt_post_critic["completed_wave_runs"] = []
                bridge.write_json_atomic(paths["runtime"], rt_post_critic)

            if rt_post_critic.get("phase") == "REFRAME_ALERT":
                if not args.dry_run:
                    sync_docs_if_enabled(bridge, paths, local_state_script, args)
                log_line(
                    "=== DISCOVERY ALERT (REFRAME) === Node '{}': {}. "
                    "Curated docs refreshed; pausing daemon for human strategic review.".format(
                        rt_post_critic.get("reframe_node_id", "?"),
                        rt_post_critic.get("reframe_rationale", ""),
                    )
                )
                return 0

        # --- PHASE C: UNIFIED `strategy` TURN ONLY WHEN NEEDED (0 EXTRA `design` TURNS!) ---
        plans = None
        stage = "core"
        full_tree = bridge.read_json(paths["tree"])
        wave_reviews = [r for r in tree.get("reviews", []) if int(r.get("wave", -1)) == next_wave]
        if args.profile:
            plans = []
            if any(r.get("verdict") == "REFRAME" for r in wave_reviews):
                return 0
            frontier_exhausted = len(get_active_frontier_nodes(full_tree)) == 0
            reserve_count = len(get_reserve_pool_nodes(full_tree))
            groups = planning_groups(tree, next_wave, efforts)
            strategy_note = ""
            if groups:
                summary_for_plan = format_summary_text(
                    bridge, spec, full_tree, runtime=runtime, show_reserve=False, journal_tail_lines=15
                )
                for group in groups:
                    rc, path, note = advisory(
                        group,
                        next_wave,
                        plans,
                        [],
                        frontier_exhausted=frontier_exhausted,
                        reserve_count=reserve_count,
                        mission_digest=mission_digest,
                        summary_text=summary_for_plan,
                    )
                    if rc:
                        return rc
                    plans.append(path)
                    strategy_note = note
            # If `strategy` ran this wave, determine Builder tier strictly from `strategy_note` (default `core`)
            # rather than inheriting a stale `[IMPL:routine]` tag from another node's Critic directive.
            stage = builder_stage(strategy_note, None if groups else wave_reviews)

        # Keep dispatch in the existing guarded Builder only.
        log_line("Launching isolated BUILDER turn (Wave {:03d}, stage={})...".format(next_wave, stage))
        runtime = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
        if (runtime["active_run_ids"] or int(runtime.get("wave", 0)) != wave
                or str(runtime.get("phase")).startswith(("BLOCKED", "REFRAME"))):
            log_line("Runtime changed during planning. Pausing before dispatch.")
            return 3
        if has_hours and start_ts + args.max_hours * 3600 - time.time() < 1:
            log_line("Time budget exhausted before Builder. Leaving wave counter unchanged.")
            return 0
        if not args.dry_run:
            # Keep runtime["wave"] at `wave` until Builder succeeds/dispatches so a mid-Builder
            # crash or timeout resumes cleanly on the exact same `next_wave` without skipping its Critic verdict!
            runtime["phase"] = "BUILDING"
            bridge.write_json_atomic(paths["runtime"], runtime)

        summary_for_builder = format_summary_text(
            bridge, spec, full_tree, runtime=runtime, show_reserve=False, journal_tail_lines=10
        )
        gpu_snap = fetch_idle_gpu_snapshot(rgo_script, args)
        builder_prompt = build_builder_prompt(
            rt_paths,
            args.project_dir,
            repo_dir,
            next_wave,
            args.max_gpus,
            plans=plans,
            mission_digest=mission_digest,
            summary_text=summary_for_builder,
            eval_status=eval_status_str,
            gpu_snapshot=gpu_snap,
        )
        rc, out, err = turn(stage, "builder", next_wave, builder_prompt)
        if rc != 0:
            log_line("BUILDER turn failed rc={}: {}".format(rc, err[:400]))
            return rc
        log_line("BUILDER turn complete ({} chars output).".format(len(out)))

        if args.dry_run:
            log_line("[DRY-RUN] single wave simulated cleanly. Exiting.")
            return 0

        # Advance wave counter once Builder completes cleanly (if Builder did not already set it)
        rt_post_build = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
        if int(rt_post_build.get("wave", 0)) < next_wave:
            rt_post_build["wave"] = next_wave
            bridge.write_json_atomic(paths["runtime"], rt_post_build)

        # Harness-level deterministic anti-cheating & Stage-B gate verification
        guard_ok, guard_msg = enforce_post_turn_guards(bridge, paths, rgo_script, args)
        if not guard_ok:
            log_line("GUARD BLOCKED AFTER BUILDER: {}".format(guard_msg))
            return 6

        # --- PHASE D: REFRESH CURATED DOCS & OPTIONAL GITHUB TRACKING SYNC ---
        if not args.dry_run:
            sync_docs_if_enabled(bridge, paths, local_state_script, args)

        waves_executed += 1

        runtime_after = normalize_runtime(bridge.read_json(paths["runtime"], default={}))
        if not runtime_after.get("active_run_ids"):
            log_line(
                "Builder finished Wave {:03d} without registering active_run_ids "
                "(phase={}). Pausing daemon cleanly.".format(
                    next_wave, runtime_after.get("phase")
                )
            )
            break

    log_line("Daemon finished cleanly after {} wave(s).".format(waves_executed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
