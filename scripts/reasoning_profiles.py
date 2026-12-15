"""Three-tier dynamic reasoning effort presets & wave stage router for ccf-autoresearch.

Matches the 3 user-selectable compute tiers (`economy`, `balanced`, `research-max`)
across all 13 research stages (including 0-token GPU monitoring & remote aggregation).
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


# Adjacent planning tasks at the same effort share one context to save overhead.
# Mapping to the 13 research stages:
#   explore  -> 初始科研方向探索 / 跨领域文献调研 / 连续失败后重新探索
#   idea     -> 核心 Idea 设计 / 数学推导与理论分析
#   design   -> 实验方案设计
#   routine  -> 常规代码编写
#   core     -> 核心算法实现
#   debug    -> 普通 Debug
#   analysis -> 实验结果分析
#   critic   -> 独立 Critic
#   final    -> 最终模拟多审稿人评审
#   (GPU 监控、指标汇总 -> 0 Token in research_daemon.py)
PROFILES = {
    "economy": dict(
        explore="medium",
        idea="medium",
        design="medium",
        routine="low",
        core="medium",
        debug="low",
        analysis="high",
        critic="high",
        final="high",
    ),
    "balanced": dict(
        explore="xhigh",
        idea="xhigh",
        design="high",
        routine="medium",
        core="high",
        debug="medium",
        analysis="high",
        critic="xhigh",
        final="xhigh",
    ),
    "research-max": dict(
        explore="ultra",
        idea="max",
        design="high",
        routine="medium",
        core="high",
        debug="medium",
        analysis="high",
        critic="max",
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


def planning_groups(tree, wave, efforts):
    """Schedule only the planning stages needed by the current wave's verdicts & frontier state.

    Active-Frontier-First Reserve Pool rule:
      - If active frontier still has live work (e.g. DEEPEN/EXTEND/DIAGNOSE on sibling nodes),
        do NOT divert into the Reserve Pool.
      - Only when active frontier is EXHAUSTED (or PIVOT / >=2 strikes / kickoff), run `explore`
        so the strategist checks the auto-expanded Reserve Pool (for potential `reopen-node`)
        alongside cross-domain literature mining.
    """
    reviews = [r for r in tree.get("reviews", []) if r.get("wave") == wave]
    verdicts = {r["verdict"] for r in reviews}
    if "REFRAME" in verdicts:
        raise ValueError("REFRAME requires human review")

    active_frontier = get_active_frontier_nodes(tree)
    frontier_exhausted = len(active_frontier) == 0
    stalled = any(
        tree.get("nodes", {}).get(r["node_id"], {}).get("strikes", 0) >= 2
        for r in reviews
    )

    if not reviews or "PIVOT" in verdicts or stalled or frontier_exhausted:
        stages = ["explore", "idea", "design"]
    elif verdicts == {"EXTEND"}:
        stages = []
    elif (
        "KILL" in verdicts
        or "PARK" in verdicts
        or any("[NEW_IDEA]" in r.get("directive", "") for r in reviews)
    ):
        stages = ["idea", "design"]
    else:
        stages = ["design"]

    groups = []
    for stage in stages:
        if groups and efforts.get(groups[-1][-1]) == efforts.get(stage):
            groups[-1].append(stage)
        else:
            groups.append([stage])
    return groups


def builder_stage(note):
    """Find explicit `Implementation: routine|core` line anywhere in note (preferring last match); default `core`."""
    found = None
    for raw in (note or "").splitlines():
        cleaned = raw.strip().lower().lstrip("#*- >`").rstrip("*`").strip()
        if cleaned == "implementation: routine":
            found = "routine"
        elif cleaned == "implementation: core":
            found = "core"
    return found or "core"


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
):
    if frontier_exhausted and reserve_count > 0:
        reserve_clause = (
            "IMPORTANT: The active frontier is currently EXHAUSTED and the Reserve Pool has "
            "{} parked candidate(s) (auto-expanded in `summary`). FIRST evaluate whether reopening "
            "the top-priority parked candidate (via `reopen-node` during Builder — max 1 revisit: "
            "e.g. adding seeds, testing on a stronger backbone, or A x B synthesis) beats opening "
            "a brand-new cold direction; if none qualifies, pivot to fresh cross-domain mining. "
        ).format(reserve_count)
    else:
        reserve_clause = (
            "Active frontier still has live work; DO NOT divert into the Reserve Pool unless "
            "new evidence explicitly triggered a parked node's `reopen_trigger`. "
        )

    tasks = {
        "explore": (
            "Explore initial or replacement directions. "
            + reserve_clause
            + "Read references/literature-crossdomain.md (problem-focused novelty: adapting/improving "
            "borrowed mechanisms is encouraged). Use both web search and "
            "python3 {lit_script} bundle {state_flags} --query ... --cross-query ... . "
            "Save an Inspiration Card via python3 {lit_script} add-card {state_flags}. "
            "Cite sources, open bottlenecks, and transfer risks."
        ),
        "idea": (
            "Develop the core idea and mathematical argument (or principled coupled pair A+B / "
            "Reserve Pool re-evaluation plan). Check assumptions, gradients, and limiting cases. "
            "Specify falsifiable predictions, nearest alternatives, and how to separate them."
        ),
        "design": (
            "Design the experiment within the GPU cap ({limit} GPUs max), including controls, "
            "native Tier-1 calibration bracket if needed, metrics, fidelity checks, full-convergence "
            "epoch horizon (no artificial epoch truncation), and Stage-A/B gate constraints. "
            "Respect the binding Critic directive. Start the note with exactly "
            "'Implementation: routine' for configs, wiring, EXTEND checkpoint resume, and standard code, "
            "OR 'Implementation: core' for losses, gradients, architecture, new mechanisms, mixed work, or uncertainty."
        ),
        "analysis": (
            "Read references/analysis-cv-ml.md. Analyze NAS metrics and diagnostics for runs {run_ids}, "
            "including full & silent pre-grokking dynamics (continuous loss/margin slope, weight_norm/rank drift), "
            "error slice gains, uncertainty/sample size, and serendipitous anomalies. Give evidence and paths only. "
            "Do not recommend a verdict. The independent Critic checks the originals and records results."
        ),
        "final": (
            "Simulate three independent CCF-A reviewer perspectives (Methodology/Theory, Empirical/Ablation, "
            "Significance/Novelty) plus an Area Chair meta-review. Read all current NAS evidence, cite exact "
            "node/run IDs, flag missing controls/ablations/seeds, and give an accept/borderline/reject readiness "
            "assessment. Keep this advisory review separate from binding verdicts and promotion decisions."
        ),
    }
    return (
        "Advisory research turn for wave {wave}. {edit_guidance}\n"
        "Read {project}/.autoresearch/mission.md, the current reviews, and tree summary "
        "(python3 {state_script} summary {state_flags}). References are under {skill_dir}. "
        "For planning read references/exploration-ccfa.md. Hard GPU limit is {limit}. "
        "No edits to code, experimental state, or verdicts. No dispatch, training, pushes, or nested Codex sessions. "
        "Only save the requested note and, for exploration, NAS literature cache and cards. "
        "Use prior notes as evidence only: {notes}.\n"
        + "\n".join(tasks[s] for s in stages)
        + "\nWrite one concise UTF-8 note (up to 600 words) to NAS at {dest} (if running from Mac without "
          "NAS mounted directly, simply output ONLY the concise note as your final response and the daemon "
          "will atomically save it to NAS at {dest}). Do not store any project files on the Mac."
    ).format(
        project=project,
        wave=wave,
        limit=max_gpus,
        notes=", ".join(notes) or "(none)",
        dest=destination,
        run_ids=", ".join(r.get("run_id", "") for r in runs),
        **rt
    )


if __name__ == "__main__":
    print(json.dumps(PROFILES, indent=2))
