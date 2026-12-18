"""Token-optimized 3-tier dynamic reasoning effort presets & lean wave router for ccf-autoresearch.

Upgrades across ALL 3 compute tiers (`economy`, `balanced`, `research-max`):
  - Eliminates redundant `analysis` LLM turn (0-token Python pre-bundles metrics/diagnostics/summary/eval locks).
  - Splits Critic into `critic` (key scientific decisions: Stage-B promotion, KILL, PIVOT, REFRAME)
    vs. `critic_light` (routine unconverged EXTEND / all-crashed / baseline fallback) so Max/XHigh is
    spent ONLY on real strategic decisions.
  - Merges `explore + idea` into ONE unified `strategy` turn (eliminating Ultra + Max double cold-start
    and preserving full literature details directly for theory/idea synthesis).
  - Merges `design` into `builder` (`core` / `routine`) since `design` and `core` share identical effort;
    Critic & Strategy directly tag `[IMPL:routine]` or `[IMPL:core]` with zero extra planning turns.
  - Fixes `PARK`/`KILL` false-triggering `strategy` while active frontier (`DEEPEN`/`EXTEND`/`DIAGNOSE`) runs.

Run directly to inspect presets offline without NAS access.
Python 3.7+ compatible, zero external dependencies.
"""

import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from research_state import get_active_frontier_nodes, get_reserve_pool_nodes  # noqa: E402


# Lean stage routing across all 3 compute tiers:
#   strategy     -> 合并: 方向探索 + 跨领域文献调研 + 核心 Idea 设计 + 数学/理论分析 (仅在首波/PIVOT/前沿耗尽/[NEW_IDEA]触发)
#   critic       -> 关键科学裁决 (Stage-B 晋级 / Tier-1 KILL / PIVOT / 跨分支综合 / REFRAME)
#   critic_light -> 轻量复核 (未收敛续跑 EXTEND / 全崩溃排查 / 无法自动匹配的基线)
#   core         -> 核心算法实现 + 实验方案设计 (合并原 design + core)
#   routine      -> 常规代码 / EXTEND 续跑 / 配置与多 Seed 扩展
#   debug        -> 首次普通 Debug / OOM / NaN 初修
#   final        -> 最终模拟多审稿人评审 (--final-review-only)
#   (0 Token in Python: GPU 监控、远程指标聚合、metrics/diagnostics 自动录入、verify-eval、摘要打包、纯 Baseline 首跑快通)
PROFILES = {
    "economy": dict(
        strategy="medium",
        critic="high",
        critic_light="medium",
        core="medium",
        routine="low",
        debug="low",
        final="high",
    ),
    "balanced": dict(
        strategy="xhigh",
        critic="xhigh",
        critic_light="high",
        core="high",
        routine="medium",
        debug="medium",
        final="xhigh",
    ),
    "research-max": dict(
        strategy="ultra",
        critic="max",
        critic_light="high",
        core="high",
        routine="medium",
        debug="medium",
        final="ultra",
    ),
}

EFFORT_FALLBACK_LADDER = ["ultra", "max", "xhigh", "high", "medium", "low"]


def next_fallback_effort(effort):
    """Return one step lower reasoning effort if a backend rejects ultra/max, or None."""
    low = (effort or "").strip().lower()
    if low in EFFORT_FALLBACK_LADDER:
        idx = EFFORT_FALLBACK_LADDER.index(low)
        if idx + 1 < len(EFFORT_FALLBACK_LADDER):
            return EFFORT_FALLBACK_LADDER[idx + 1]
    return None


def clamp_effort_to_ceiling(effort, ceiling):
    """Clamp requested effort to a cached backend ceiling along EFFORT_FALLBACK_LADDER."""
    req = (effort or "").strip().lower()
    cap = (ceiling or "").strip().lower()
    if not req or not cap:
        return effort
    if req in EFFORT_FALLBACK_LADDER and cap in EFFORT_FALLBACK_LADDER:
        if EFFORT_FALLBACK_LADDER.index(req) < EFFORT_FALLBACK_LADDER.index(cap):
            return cap
    return effort


def choose_critic_stage(tree, ingested_node_ids, completed_runs):
    """Route trivial/obvious waves to `critic_light` so Max/XHigh is reserved for high-stakes scientific verdicts."""
    nodes = tree.get("nodes", {}) or {}
    unreviewed_nodes = [
        n
        for n in nodes.values()
        if (not n.get("is_baseline"))
        and n.get("status") in ("completed", "keep", "discard", "crash", "milestone")
        and not n.get("critic_verdict")
    ]
    focus_nodes = [nodes[nid] for nid in (ingested_node_ids or []) if nid in nodes] or unreviewed_nodes

    # All runs failed/crashed/stalled/nan with no converged completed non-baseline result -> lightweight critic
    if completed_runs and all(r.get("outcome") != "done" for r in completed_runs):
        if not any(n.get("status") == "completed" and not n.get("is_baseline") for n in focus_nodes):
            return "critic_light"

    if not focus_nodes:
        return "critic_light"

    # Baseline-only fallback (when auto fast-track couldn't match metrics.json unambiguously)
    if all(n.get("is_baseline") for n in focus_nodes):
        return "critic_light"

    # All focus nodes crashed -> lightweight critic
    if all(n.get("status") == "crash" for n in focus_nodes):
        return "critic_light"

    # Pure unconverged / pre-grokking continuation on Stage-A (no serendipity alert) -> obvious EXTEND -> light critic
    if (
        all(n.get("unconverged_or_grokking_flag") for n in focus_nodes)
        and not any(n.get("serendipity_flag") for n in focus_nodes)
        and not any(n.get("stage") == "B" for n in focus_nodes)
    ):
        return "critic_light"

    return "critic"


HITL_TRIGGER_ACTIONS = ("promote_reserve", "prioritize", "guide", "resolve_reframe", "request_stage_b")


def planning_groups(tree, wave, efforts, active_human_directives=None):
    """Schedule ONLY a single unified `strategy` turn when new direction/idea synthesis is genuinely needed.

    Token-saving invariants:
      - `design` is merged into `builder` (zero extra design-only cold-start turns).
      - `explore + idea` are merged into ONE `strategy` turn (zero Ultra+Max double cold-start).
      - Active-Frontier-First: if any node in this wave has `DEEPEN`/`EXTEND`/`DIAGNOSE` (and no explicit
        `[NEW_IDEA]` or `PIVOT`), sibling `PARK`/`KILL` verdicts do NOT trigger a `strategy` turn!
      - Pending unconsumed HITL directives requiring exploration/planning force one `strategy` turn.
    """
    reviews = [r for r in tree.get("reviews", []) if r.get("wave") == wave]
    verdicts = {r["verdict"] for r in reviews}
    if "REFRAME" in verdicts:
        raise ValueError("REFRAME requires human review")

    if active_human_directives:
        for hd in active_human_directives:
            if (
                str(hd.get("status") or "active") == "active"
                and hd.get("consumed_wave") is None
                and str(hd.get("action") or "guide").lower() in HITL_TRIGGER_ACTIONS
            ):
                return [["strategy"]]

    active_frontier = get_active_frontier_nodes(tree)
    frontier_exhausted = len(active_frontier) == 0
    stalled = any(
        tree.get("nodes", {}).get(r["node_id"], {}).get("strikes", 0) >= 2
        for r in reviews
    )
    explicit_new_idea = any("[NEW_IDEA]" in (r.get("directive") or "") for r in reviews)
    all_dead_or_parked = bool(verdicts) and verdicts.issubset({"KILL", "PARK"})

    if (
        not reviews
        or "PIVOT" in verdicts
        or stalled
        or frontier_exhausted
        or explicit_new_idea
        or all_dead_or_parked
    ):
        return [["strategy"]]
    return []


def builder_stage(note="", reviews=None):
    """Determine `routine` vs `core` Builder effort from strategy note or Critic directives (0 extra LLM turns)."""
    found = None
    for raw in (note or "").splitlines():
        cleaned = raw.strip().lower().lstrip("#*- >`").rstrip("*`").strip()
        if cleaned == "implementation: routine" or "[impl:routine]" in cleaned:
            found = "routine"
        elif cleaned == "implementation: core" or "[impl:core]" in cleaned:
            found = "core"
    if found:
        return found

    revs = list(reviews or [])
    if revs:
        for r in revs:
            d_low = (r.get("directive") or "").lower()
            if "[impl:core]" in d_low or "implementation: core" in d_low:
                return "core"
            if "[impl:routine]" in d_low or "implementation: routine" in d_low:
                found = "routine"
        if found:
            return found
        verdicts = {r.get("verdict") for r in revs}
        if verdicts and verdicts.issubset({"EXTEND", "DIAGNOSE"}):
            return "routine"
    return "core"


def advisory_prompt(
    stages,
    rt,
    project,
    wave,
    max_gpus,
    notes,
    destination,
    runs,
    frontier_exhausted=False,
    reserve_count=0,
    mission_digest="",
    summary_text="",
    human_directives_block="",
):
    if frontier_exhausted and reserve_count > 0:
        reserve_clause = (
            "IMPORTANT: The active frontier is EXHAUSTED and the Reserve Pool has {} parked candidate(s) "
            "(auto-expanded in the inlined summary below). FIRST evaluate whether reopening the top-priority "
            "parked candidate (`reopen-node` in Builder — max 1 revisit) beats opening a brand-new cold direction; "
            "if none qualifies, pivot to fresh cross-domain mining. "
        ).format(reserve_count)
    else:
        reserve_clause = (
            "Active frontier still has live work; DO NOT divert into the Reserve Pool unless new evidence "
            "explicitly matched a parked node's `reopen_trigger`. "
        )

    tasks = {
        "strategy": (
            "UNIFIED STRATEGY + CORE IDEA + EXPERIMENT SPEC TURN (replaces separate explore/idea/design turns).\n"
            + reserve_clause
            + "\n1. Cross-Domain Mining & Problem-Focused Novelty (read `{skill_dir}/references/literature-crossdomain.md` "
            "and `{skill_dir}/references/exploration-ccfa.md` only as needed): run "
            "`python3 {lit_script} bundle {state_flags} --query ... --cross-query ...` plus web search if literature "
            "has not already been mined for this bottleneck; save an Inspiration Card via `lit_search.py add-card`.\n"
            "2. Core Mechanism & Theory: design 1-2 orthogonal Tier-1 hypotheses (or a principled co-dependent pair A+B / "
            "Reserve Pool re-evaluation plan). Check assumptions, gradients, limiting cases, falsifiable predictions, "
            "and nearest alternatives.\n"
            "3. Actionable Experiment Plan (<= {limit} GPUs max): specify controls, native 3-point Tier-1 LR/WD/temp "
            "calibration bracket if needed, full-convergence epoch horizon (NO artificial epoch truncation), fidelity "
            "checks, and Stage-A/B gate constraints.\n"
            "4. Start the note with `Implementation: routine` (configs/wiring/checkpoint resume/standard code) "
            "OR `Implementation: core` (new losses/gradients/architectures/mechanisms)."
        ),
        "final": (
            "Simulate three independent CCF-A reviewer perspectives (Methodology/Theory, Empirical/Ablation, "
            "Significance/Novelty) plus an Area Chair meta-review. Cite exact node/run IDs from the NAS evidence, "
            "flag missing controls/ablations/seeds, and give an accept/borderline/reject readiness assessment. "
            "Keep this advisory review separate from binding verdicts and promotion decisions."
        ),
    }

    mission_block = (
        "\n\n### Inlined Mission Digest (full charter at `{}/.autoresearch/mission.md`)\n{}".format(
            project, mission_digest
        )
        if mission_digest
        else ""
    )
    summary_block = (
        "\n\n### Inlined NAS Tree & Reserve Pool Summary (0-token pre-fetched; no need to re-run `summary`)\n{}".format(
            summary_text
        )
        if summary_text
        else ""
    )

    stage_body = "\n".join(tasks[s] for s in stages if s in tasks)
    rendered = (
        "Advisory research turn for Wave {wave:03d}. {edit_guidance}\n"
        "Hard GPU limit: {limit}. No edits to repo source code, tree verdicts, or GPU dispatch/pushes. "
        "Only save the requested concise note (and for `strategy`, NAS literature cache/cards). "
        "Prior notes: {notes}."
        "{mission_block}"
        "{summary_block}\n\n"
        + stage_body
        + "\nLanguage rule: Write all human-facing prose, motivations, hypotheses, and review notes in Simplified Chinese (简体中文), keeping technical acronyms/metrics (`OOF`, `BAcc`, `AUROC`, `NLL`, `Stage-A/B`), `node_id`s, and `Implementation: core|routine` tags in English."
        + "\nWrite one concise UTF-8 note (up to 650 words) to NAS at `{dest}` (if running from Mac without "
          "NAS mounted directly, output ONLY the concise note as your final response and the daemon will "
          "atomically save it to NAS). Never store project files on Mac."
    ).format(
        project=project,
        wave=wave,
        limit=max_gpus,
        notes=", ".join(notes) or "(none)",
        mission_block=mission_block,
        summary_block=summary_block,
        dest=destination,
        run_ids=", ".join(r.get("run_id", "") for r in runs),
        **rt
    )
    if human_directives_block:
        rendered = (
            "### BINDING HUMAN-IN-THE-LOOP (HITL) DIRECTIVES (HIGHEST PRIORITY)\n"
            + human_directives_block.strip()
            + "\n\n"
            + rendered
        )
    return rendered


if __name__ == "__main__":
    print(json.dumps(PROFILES, indent=2))
