---
name: ccf-autoresearch
description: >-
  CCF-A conference-grade autonomous iterative research skill for CV, multimodal,
  and ML algorithm research on Codex CLI. Replaces fragile periodic-ping single
  sessions with an event-driven zero-token outer daemon, 100% NAS-persisted
  solution trees, code-enforced Stage-A-before-Stage-B gating (protecting
  delayed grokking, scale-inverted high-ceiling ideas, coupled mechanisms, and
  serendipitous discoveries), independent CCF-A Area Chair critic turns,
  cross-domain literature/GitHub mining, and curated GitHub milestone syncing.
metadata:
  short-description: CCF-A CV/Multimodal/ML autonomous research with NAS state & anti-false-negative gates
---

# CCF-A Autoresearch (CV / Multimodal / ML)

Run continuous, rigorous, publication-grade autonomous research loops for CCF-A venues (CVPR, ICCV, ECCV, NeurIPS, ICML, ICLR, AAAI, TPAMI, ACM MM). **Default control host: `gpu-ctrl`** (NAS mounted directly at `/mnt/nas`, daemon runs inside `tmux` on `gpu-ctrl` for 24/7 autonomy even when Mac sleeps, dispatching GPU experiments cluster-wide across all idle GPUs via `$remote-gpu-orchestrator`). Zero project files are stored on Mac.

## Required user choice for each new project

Ask explicitly “这个新项目选择保守模式（严格逐级晋升）还是激进模式（先探索开发域、再验证）？” unless the user already chose for this specific project. No default, automatic recommendation acceptance, prior-project inheritance or inference from reasoning effort. Without a decision, discuss a draft only. Never fabricate confirmation. After the choice set research_mode and mode_confirmed_by_user in the charter. Pass the same --research-mode to validate-mission --write-to-nas, init and the daemon.

- conservative keeps the original seven-verdict workflow and [Critic](references/gatekeeper-critic.md).
- aggressive uses [discovery, mechanism and confirmation guidance](references/aggressive.md) and two additional verdicts. It adds Stage E before formal validation and a separate final Stage C. It never weakens Stage B, data boundaries or error handling.
- Existing confirmed projects resume with their recorded choice. Pre-upgrade initialized projects may continue the unchanged legacy protocol. To change mode, finish in-flight work, pause the daemon between waves, obtain the user's explicit choice and prepare a new charter. Use research_state.py switch-mode with project flags, --after-wave N --mission-file PATH --research-mode MODE --dry-run, then apply without --dry-run. Preserve journals, tree, reviews, ledgers, run paths and the original deadline. Never re-init during migration. Verify the resumed wave and current policy.

## Hard Invariants

1. **100% NAS Persistence (Zero Local Project Files)**: Every project repo (`<nas_project>/repo`), state tree (`<nas_project>/.autoresearch/`), literature cache, review log, and GPU run output (`$RGO_JOB_DIR`) MUST live on NAS. Never clone project repos, download datasets/PDFs, or dump experiment logs onto the local Mac.
2. **Code-Enforced Stage-A-Before-Stage-B Gate (With Scaling-Slope Channel)**: Codex may autonomously launch large-scale / full-benchmark / multi-seed (`Stage-B`) batches **ONLY AFTER** `scripts/research_state.py check-stage-b` passes. Promotion requires:
   - At least one completed `Stage-A` small-scale pilot (or scaling-slope probe) for this direction;
   - Supporting evidence via ANY of 3 valid scientific paths: (a) primary metric lift, (b) targeted error-slice lift within primary-metric tolerance, OR (c) verified **Scaling-Slope Evidence** showing a scale-inverted Tier-1 mechanism closes the gap monotonically as data/model/batch scales up;
   - Locked evaluation/split file SHA256 integrity (anti-reward-hacking);
   - An independent Critic verdict of `DEEPEN` with `--approve-stage-b`.
3. **Never Arbitrarily Truncate Epochs (Protect Full & Silent Pre-Grokking)**: Scale down `Stage-A` by reducing *problem width* (smaller stratified subset, lighter backbone, fewer seeds), **NOT** by artificially chopping training epochs. Watch for BOTH late-improving curves AND **silent pre-grokking cleanup phases** (discrete `acc/mAP` flat while continuous `val_loss`/`margin` improves OR `weight_norm`/effective rank drifts steadily under saturated train loss). Choose `EXTEND` (preserving `run_history`) rather than `KILL`.
4. **Principled Mechanisms Over Trick-Stacking (Without Starving New Ideas)**:
   - Pre-register every hypothesis as `Tier-1` (mechanism/paradigm, including **principled co-dependent pairs `(A+B)`**), `Tier-2` (supporting component), or `Tier-3` (add-on engineering trick).
   - **Native Mechanism Calibration** (e.g., parallel 3-point log-scale LR/WD/temperature bracket when testing a new Tier-1 loss/optimizer) is encouraged as part of Tier-1 evaluation—NOT penalized as trick-stacking. What stays banned is consecutive add-on trick stacking (EMA/MixUp/TTA).
   - **Pre-Kill Fidelity Rule**: Never `KILL` a promising Tier-1 idea before ruling out silent implementation bugs (gradient flow / 1-minute toy sanity check).
5. **Protect Serendipity & Problem-Focused Novelty**:
   - Unexpected large gains on secondary axes (OOD, ECE calibration, 3×+ convergence/memory efficiency, or exposing universal SOTA flaws) set `serendipity_flag` (exempt from strikes) and allow the Critic to issue **`REFRAME`** (Discovery Alert pausing for human strategic steering).
   - Prior-work checks focus primarily on **whether the target problem/bottleneck is already cleanly solved**; borrowing, adapting, and improving methods from other domains is encouraged rather than harshly rejected.
6. **Mission Charter Validation & Explicit User Launch Gate (6 Mandatory Items)**: NEVER write an unvalidated `mission.md` or launch `research_daemon.py` using guessed defaults! Before persisting anything to NAS or launching:
   - Run **Phase -1 (`validate-mission`)** to check the user's Mission Charter (frontmatter + body) for 🔴 **Red Blockers** (placeholders, Mac/tmp paths, missing NAS paths/eval locks/Stage-A&B scope, missing or conflicting 6 launch items, `stage_b_suites` vs. `stage_c_blind_suites`/dev overlap, or external suite paths contradicted by blanket body bans) and 🟡 **Yellow Quality Warnings** (missing diagnostic slices, missing `stage_b_suites`/`stage_c_blind_suites` paper validation plan, missing forbidden boundaries, missing multi-seed Stage-B rigor, or Stage-A short-epoch caution);
   - Present missing/ambiguous items with concrete fill-in options and **discuss any open questions with the user BEFORE writing `mission.md` to NAS**;
   - Explicitly confirm ALL 6 mandatory launch items: (1) **Validated Mission Charter (`mission.md`)**, (2) **`--max-gpus <K>`**, (3) **`--max-hours <H>` and/or `--max-waves <N>`**, (4) **target GitHub repo (`--github-repo <owner/repo|url>` or explicit `none`)**, (5) **reasoning compute tier (`--profile economy | balanced | research-max | research-ultra` or uniform `--reasoning-effort`)** and (6) **explicit research mode** — `research_daemon.py` programmatically re-validates `mission.md` and rejects launches with any Red blocker or parameter mismatch!
7. **Pareto Protection, Bounded Reserve Pool (`PARK`, cap=8) & Anti-Starvation Scheduling Governance**:
   - **Pareto Protection Gate**: A non-collapsed candidate with a clear gain on any `secondary_metrics` or diagnostic slice MUST NOT be permanently `KILL`ed (requires `--pareto-override-reason` to override). Prefer `INCUBATE` (or `DIAGNOSE` in `conservative` mode) if active focus `< M`, or `PARK` into the Reserve Pool if focus slots are full. Surface small-slice variance hints so noisy slices can be overridden cleanly rather than saturating `M`.
   - **Active Focus WIP Cap (`M = 3`), Legacy Transition & Aging Preemption (`W_max = 2`)**: At most `M=3` concurrent `INCUBATE`/`DEEPEN` lineages may stay active (each capped at `3` incubation trials). Legacy projects already above `M` enter a smooth **WIP Transition Period** (`wip_overflow_transition=true`: freeze new admissions and drain or park weakest excess lineages to `<= M` without killing in-flight work). Any approved focus lineage waiting `>= 2` waves without follow-up automatically escalates to **P0 Mandatory Preemption** in the next wave (never starved behind screening queues or runtime-matching heuristics).
   - **Bounded Reserve Pool (`cap = 8`, max `1` auto revisit, Stage-E Pareto-Aware)**: Strictly dominated overflow is evicted first (`evicted_from_reserve`, still visible in Web UI). In `aggressive` mode, dominance compares Stage-A **and** Stage-E gains (`macro_bacc`, `macro_auroc`, `worst_domain`), and `graduation_ready` candidates are NEVER evicted. While active focus/frontier runs, parked items defer unless a slot opens or a `reopen_trigger` matches; reopened nodes (`revisit_count >= 1`) cannot be re-parked.
   - **Graduation Gate, `stage_b_suites` & One-Shot `stage_c_blind_suites`**: Mature fidelity-verified lineages meeting `graduation_min_signals` (`>= 2` Stage-E signals & non-negative `macro_bacc`, or source/slice/scaling channels) surface as `graduation_ready` (up to `max_stage_b_per_lineage=1` per lineage and `max_stage_b_candidates=4` globally). Critic MUST either issue `DEEPEN --approve-stage-b` (auto-executing read-only `stage_b_suites` with zero feedback tuning; bypasses WIP `M` and restores parked status) OR explicitly decline with `--reject-graduation-reason`. Once `stage_b_suites` finish and `stage_c_blind_suites` exist, Critic issues `REFRAME` to pause and send a zero-token QQ/SMTP confirmation email before any one-shot blind Stage-C run.
   - **Exploration Floor, Atomic `jobs.json` Packing & Duration-Matched Batch-Fill**: On `max_gpus >= 2`, `explore_gpu_reserve=auto` holds `1` GPU (`max_gpus` 2–3) or `2` GPUs (`max_gpus >= 4`) for fresh `new_mechanism` exploration (`0` on single-GPU), and `new_family_cadence=4` forces a fresh family pilot after 4 consecutive waves without one (on `1` GPU, `starved_p0` runs first and `new_family_due` carries to the very next wave). Critic batches multi-node approvals; Builder prefers packing same-wave parallel jobs into ONE multi-job `jobs.json` (and registers multiple `run_id`s via `--active-run-ids` when heterogeneous protocols cannot share a run — never assert single-manifest across a wave), grouping similar-duration P1/P2 jobs while never deferring `starved_p0`.
8. **Event-Driven Continuity Over Self-Scheduled Cron**: Never create self-pinging cron timers inside a long chat session. Use `scripts/research_daemon.py` for zero-token monitoring (tracking concurrent `active_run_ids` lists so partial-batch repairs never orphan healthy jobs), independent Critic and role-specific Strategy/Builder turns routed by `--profile`, and curated GitHub sync (`research/log` branch; `main` pristine).
9. **Zero-token self-alerts without model polling**. Follow [alert setup](references/attention.md) for unattended launches and resumes:
   - **Primary (controller-side self-email, works when Mac sleeps/locks)**: `research_daemon.py` automatically sends zero-token SMTP self-alerts via `scripts/notify_email.py` whenever private credentials exist at `~/.config/ccf-autoresearch/email.env` (outside the skill/git repo; default events: `needs_confirmation`, `unexpected_stop`, `finished`, `deadline`; pass `--no-email-notify` to opt out). Emails go **strictly to the user's own configured address** with concise summaries only (never raw secrets, never third parties).
   - **Optional complement (Mac desktop watcher)**: When launched from an awake Mac, you may also run `scripts/attention_mac.py` for local macOS notifications/dialogs using read-only SSH checks.
   - No scheduled model turns, unattended replies, third-party messages, or recurring model costs for monitoring. Normal research turns still use the model. Respect opt-outs and the campaign deadline.


## Modular Protocols (Read Only What Current Phase Needs)

- **Mission Charter Template (Project Kickoff)**: Use [references/mission-template.md](references/mission-template.md) to capture the user's brief into NAS `<project_dir>/.autoresearch/mission.md` before Wave 1 so every Critic/Builder turn honors exact paper goals, NAS paths, and hard constraints.
- **Exploration, Hypothesis Tiers, Coupled Pairs & Scaling Funnel**: Read [references/exploration-ccfa.md](references/exploration-ccfa.md) before proposing new nodes or pivoting.
- **Cross-Domain Literature & Problem-Focused Prior-Work Audit**: Read [references/literature-crossdomain.md](references/literature-crossdomain.md) during project kickoff, on `PIVOT`, or after 2 stagnant waves.
- **CV / Multimodal / ML Diagnostics, Silent Pre-Grokking & Serendipity**: Read [references/analysis-cv-ml.md](references/analysis-cv-ml.md) when designing `diagnostics.json` or analyzing completed runs.
- **Independent Area Chair Critic & Seven-Way Verdicts**: Read [references/gatekeeper-critic.md](references/gatekeeper-critic.md) during the read-only Critic phase (`DEEPEN | EXTEND | DIAGNOSE | PARK | PIVOT | KILL | REFRAME`).

## Standard End-to-End Workflow

### Phase -1: Mission Charter Validation & Guided Completion (BEFORE Writing to NAS)

Whenever the user starts a new project (whether they supply a filled Markdown charter or a few sentences of natural-language requirements):
1. **Structure in Dialogue First (Zero Disk Writes)**: Convert the user's brief into the structured format in [references/mission-template.md](references/mission-template.md) (YAML frontmatter + Chinese sections) **without writing to NAS yet**.
2. **Offline Compliance Check (`--offline`)**: Run the validator on the draft via stdin:
   ```bash
   python3 scripts/research_state.py validate-mission --mission-file - --offline <<'EOF'
   <draft mission.md>
   EOF
   ```
3. **Discuss & Complete With the User**:
   - Report all **🔴 Red Blockers** (must fix before persisting) and **🟡 Yellow Quality Suggestions** (diagnostic slices, anti-pseudo-innovation boundaries, multi-seed Stage-B, or Stage-A short-epoch caution — confirm explicitly if it is a naturally short-epoch LoRA/VLM fine-tuning task vs. from-scratch training).
   - Provide concrete recommended values/options to help fill every gap, and **resolve all questions with the user before writing anything to disk**.
4. **Live NAS Pre-Flight & Gated Atomic Write**: Once the user confirms the final charter, run live NAS pre-flight validation (`repo_dir`, `eval_files`, `dataset_nas_path`, `conda_env`) and atomically write `<project_dir>/.autoresearch/mission.md` **only if validation passes**:
   ```bash
   python3 scripts/research_state.py validate-mission \
     --mission-file - \
     --project-dir /mnt/nas/projects/<name> \
     --research-mode <USER_SELECTED_MODE> --write-to-nas <<'EOF'
   <confirmed mission.md>
   EOF
   ```
   *(Pass `--strict` if you also want Yellow warnings to block persistence; `research_daemon.py` automatically runs live Mission Charter validation at startup—blocking on Red blockers and printing Yellow warnings prominently, or blocking on Yellow too when `--strict-mission` is passed.)*

### Phase 0: Initialize NAS Project Contract (Once Per Project)

```bash
python3 scripts/research_state.py init \
  --project-dir /mnt/nas/projects/<name> \
  --research-mode <USER_SELECTED_MODE> \
  --repo-dir /mnt/nas/projects/<name>/repo \
  --title "<Research Topic>" \
  --venue "CVPR/NeurIPS/ICLR" \
  --primary-metric "val_acc" \
  --direction "maximize" \
  --stage-a-min-gain 0.005 \
  --eval-files "eval.py,data/splits.json" \
  --github-repo "<owner/repo>"
```

### Phase 1: Continuous Autonomous Loop (Event-Driven Daemon)

**Mandatory Pre-Launch Confirmation & Startup Parameter Confirmation Table**: Before starting or resuming `research_daemon.py` for ANY campaign, verify the user has **explicitly confirmed ALL 6 items** (`mission.md`, `--max-gpus`, `--max-hours`/`--max-waves`, `--github-repo`, `--profile`/`--reasoning-effort`, and `--research-mode`), AND **always display the complete parameter confirmation table below** (can be copied directly from `validate-mission` output) so the user explicitly reviews and confirms BOTH the research mode settings AND every scheduling/governance default before launching:

| 类别 | 参数 | 默认设定 / 当前值 | 说明 |
|---|---|---|---|
| **科研模式与边界** | `research_mode` | `<conservative \| aggressive>` (`mode_confirmed_by_user: true`) | 必填；禁止推断或沿用旧项目 |
| | `development_domains` / `confirmation_domains` | `<[...]>` / `<[...]>` | 开发域与最终确认域严格隔离 |
| **论文验收套件与毕业** | `stage_b_suites` | `<[name \| /abs/path \| desc] \| []>` | 毕业后自动跑的只读论文主表/消融/跨基准套件（禁回喂调参） |
| | `stage_c_blind_suites` | `<[name \| /abs/path \| desc] \| []>` | 一次性盲测套件（定型后 `REFRAME` 邮件确认再跑） |
| | `graduation_policy` | `>= 2 项信号 & 主开发指标>=0 \| 每谱系 1 个 \| Top-4 谱系` | 谱系成熟后强制触发毕业评审，防止领先节点停死在 Stage-A |
| **算力与预算** | `max_gpus` / `max_hours` / `max_waves` | `<K>` / `<H>` / `<N>` | GPU 硬上限 + 至少一项时长/波次上限 |
| | `profile` / `model` / `service_tier` | `<tier>` / `gpt-6.3-astra` / `""` (standard) | 推理档位、模型与是否加速 |
| | `github_repo` / `--sync-github` | `<owner/repo \| none>` | 仅同步 curated `research/*.md` |
| **调度防饿死与探索** | `max_active_focus` (`M`) | `3` | `INCUBATE`/`DEEPEN` 同时在研谱系上限 |
| | `max_wait_waves` (`W_max`) | `2` | 获批重点方向等待 >= 2 波自动 P0 强制抢占 |
| | `incubation_trials` | `3` | 单条 `INCUBATE` 谱系最多 3 次后续实验 |
| | `reserve_capacity` / `max_auto_revisits` | `8` / `1` | 候选池上限 8（优先淘汰严格被支配项），自动最多复审 1 次 |
| | `explore_gpu_reserve` / `new_family_cadence` | `auto` (4+卡留2, 2-3卡留1, 单卡留0) / `4` | 探索专卡保底 + 连续 4 波无新家族强制插入 |
| | `pareto_protection` / `batch_fill_gpus` | `true` / `true` | 次指标/切片防误杀（提示：若小切片噪声大可由 Critic 附 `--pareto-override-reason` 覆盖或禁用）+ 多卡同波批量填槽 |
| **监控与自愈** | 看门狗与邮件提醒 | `stall=25m`, `nan=5`, `repairs=2`, `predispatch=2`, QQ/SMTP | `research_daemon.py` 启动日志也会同步打印完整确认表 |

If any item is missing or unconfirmed, ask the user first—`research_daemon.py` programmatically rejects launches missing GPU cap, duration/wave budget, reasoning tier, valid research mode, or unconfirmed GitHub repo (when `--sync-github` is enabled)!

Always map user launch preferences explicitly to `research_daemon.py` flags before starting the daemon in `tmux`:
- Failure handling for authorized unattended campaigns defaults to bounded Stage-A engineering repair. Use the built-in policy directly. Omit `--pause-on-failure` unless the user or applicable rules require read-only diagnosis. Respect stricter project restrictions and existing authorizations. A standalone request to diagnose a failed run grants no repair permission. Use `--approved-repair-run <run_id>` only with explicit approval for that run.
- Max concurrent GPUs (**REQUIRED**): `--max-gpus <K>` (enforced both in Builder/Repair prompts and by post-turn daemon kill-switch).
- Duration / waves (**AT LEAST ONE REQUIRED**): `--max-hours <H>` (e.g. `12`) and/or `--max-waves <N>` (e.g. `6`).
- Target GitHub repository (**REQUIRED if syncing**): `--github-repo <owner/repo|url> --sync-github` (verified against `origin` before pushing to `research/log`; omit `--sync-github` if user opts out).
- Reasoning compute tier (**REQUIRED — ask the user!**): map 省钱档 -> `--profile economy`, 均衡档 -> `--profile balanced`, Max -> `--profile research-max`, Ultra -> `--profile research-ultra`. (Only use `--reasoning-effort <level>` instead of `--profile` if the user explicitly asks for one uniform effort across every stage.)
- Fast acceleration on/off: **default standard tier `--service-tier ""`** (saves 33%–50% token/credit cost during unattended multi-hour GPU runs); pass `--service-tier priority` ONLY if the user explicitly requests fast interactive acceleration.
- Self-email alerts (auto-enabled on `gpu-ctrl` when `~/.config/ccf-autoresearch/email.env` is configured): sends zero-token QQ/SMTP self-emails on human-review pauses, unexpected stops, deadline cutoff, and clean completion (pass `--no-email-notify` to disable for a run, or `--email-events needs_confirmation,unexpected_stop` to restrict events).

```bash
# Run inside tmux on gpu-ctrl (default control host with direct NAS mount):
python3 ~/.codex/skills/ccf-autoresearch/scripts/research_daemon.py \
  --project-dir /mnt/nas/projects/<name> \
  --max-gpus <USER_SPECIFIED_GPUS> \
  --max-hours <USER_SPECIFIED_HOURS> \
  --github-repo "<USER_CONFIRMED_OWNER/REPO>" \
  --model gpt-6.3-astra \
  --research-mode <USER_SELECTED_MODE> \
  --role-context \
  --profile <USER_SELECTED_TIER: economy|balanced|research-max|research-ultra> \
  --poll-interval 180 \
  --sync-github
```
*(When running directly inside `tmux` on `gpu-ctrl`, `--codex-mode` auto-defaults to `local` using `gpu-ctrl`'s own `~/.codex/config.toml` provider—pass `--model ""` to inherit `gpu-ctrl`'s configured default model if its provider does not expose `gpt-6.3-astra`. If invoked from Mac, `--codex-mode` defaults to `remote` on `--server gpu-ctrl` so nothing runs on Mac; pass `--codex-mode local` on Mac ONLY if you specifically want to use Mac's official `gpt-6.3-astra` / `ultra`/`max` quota while keeping 100% project files on NAS and keeping Mac awake.)*

**After dispatch, before leaving the launching chat**, complete [the alert setup](references/attention.md): verify controller-side self-email status (`python3 scripts/notify_email.py --check` on `gpu-ctrl`) and optionally start/verify the Mac desktop watcher if desired. Record which alert channels are active and when checks stop. Do not claim a live alert on the basis of a tmux session alone.

### Reasoning Compute Tiers (Token-Optimized Per-Stage Dynamic Effort Routing)

| 阶段 | economy | balanced | research-max | research-ultra |
|---|---|---|---|---|
| 创新构思 strategy | Medium | XHigh | Max | Ultra |
| 深度评审 critic | High | XHigh | Max | Ultra |
| 常规评审 critic_light | Medium | High | High | Max |
| 核心实现 core | Medium | High | High | Max |
| 常规实现 routine | Low | Medium | Medium | High |
| 故障修复 debug | Low | Medium | Medium | High |
| 最终评审 final | High | XHigh | Max | Ultra |

Use `python3 scripts/reasoning_profiles.py` to inspect presets. The profile and conservative/aggressive research mode are independent choices. Max is capped at Max. Keep the selected model, service tier and absolute deadline unchanged during handoff. Final review still requires an explicit request.

**Context management**. The controller packs the shared charter before wave-specific input. Prefer the focused tree, latest evidence, user directives and current plan. Inspect original artifacts for missing detail or verification. Preserve all original records. On the Linux controller, `--role-context` enables bounded same-role session reuse for Strategy and Builder only. Never use the most recent session implicitly. Start fresh on role, effort or contract changes, expired history or ambiguous identity. Use independent fresh sessions for Critic, final review, repairs and diagnostics. Treat old plans, approvals, GPU snapshots, commands and run IDs as history only. Recheck live guards on every turn. Keep compact context even if resumption is unavailable.

- **Zero-Token Baseline Fast-Track & Tiered Critic**: Unambiguous baseline-only waves auto-record at 0 tokens and jump straight to `strategy`; unconverged `EXTEND` / all-crash waves route to `critic_light` rather than burning `Max`/`XHigh`; an unrelated parked or killed sibling alone does not require fresh planning.
- **Cached Effort Fallback**: If a backend rejects `ultra`/`max`, `research_daemon.py` steps down along `ultra -> max -> xhigh -> high -> medium -> low` and caches the ceiling for the rest of the daemon run. Short advisory notes stay on NAS under `.autoresearch/runtime/notes/`.

Only when requested, add `--final-review-only` with the confirmed launch parameters on an idle project for one advisory review simulating three CCF-A reviewers + Area Chair. It exits without submitting experiments, changing verdicts, or pushing to GitHub.

### Wave Execution

Each wave executes role-specific turns (2–3 turns/wave instead of 4–6):
1. **0-Token Aggregate, Auto-Ingest, Audit Table & Eval Lock Check**: Aggregates completed `active_run_ids`, reads `$RGO_JOB_DIR/{metrics.json,diagnostics.json}` directly into `tree.json` (detecting Silent Pre-Grokking & Serendipity), builds a **0-Token Markdown Audit Table** (`ΔBase / ΔParent`, secondary, Stage-E, fidelity, flags), verifies eval SHA256 hashes, and injects a compact **L1 Method Family Index** (capped at 15 families) while preserving full directives for current/starved/graduation/Stage-B-pending nodes. Unambiguous baseline-only waves fast-track directly to Step 3 with 0 Critic tokens; routine negative single-signal Stage-E screens without new leaders/graduation/serendipity route to `critic_light`.
2. **Single Tiered Critic (`critic` or `critic_light`)**: Receives the 0-token audit table + evidence packet + cached `CLI_CHEAT_SHEET` prefix (normal waves do NOT `cat SKILL.md`/`references/*.md`/`scripts/*.py`; `mission.md` SHA256 change triggers a one-wave re-read notice). Enforces Pre-Kill Fidelity before `KILL`, checks Per-Slice Champions & Reserve Pool, records binding verdicts via atomic **`record-review-batch --file -`** (zero stray files on error, deferred reserve eviction) or single `record-review`, and tags `[IMPL:routine]` or `[IMPL:core]`. Use read-only `research_state.py query` for targeted L2 history lookups. On `REFRAME`, daemon pauses cleanly with a Discovery Alert.
3. **Plan only when needed**. Use [planning and memory](references/planning.md) for scoped pivots, plan cards, memory, budget and per-wave usage. L0 executes an eligible action with no planning call. L1 updates a branch. L2 reviews scientific direction and proposes 3–5 conditional options. Active screens never suppress a breakthrough, exhausted direction, required stagnation review or five-wave innovation review. Every plan remains advisory. The guarded Builder still pre-registers each node and runs the full GPU probe, locks and gates. Use detached dispatch without `--watch` and preserve the user’s GPU and time limits.
   - **Before dispatch**, advance the wave and consume pending human instructions only after registration in `active_run_ids`. For an empty turn the Builder must verify that nothing was submitted and end with `CCF_NO_DISPATCH {"action":"repair","submitted":false,"reason":"missing prerequisite"}`. Use `alternative` for an isolated dead end or `review` for required decisions. Use `complete` only for actual mission completion with a nonempty final report identified by `"report":"research/filename.md"`.
   - **Same-wave recovery** permits one Stage-A prerequisite repair and then one authorized alternative within the original deadline, GPU quota and evaluation protocol. Verify the queue and manifests first. For incomplete nested folds, preserve fixed group assignments, verify reconstructed orders independently and keep the branch on hold until verified. Never bypass an approval, change the protocol or use target data. Set `--max-predispatch-recoveries` to 0, 1 or 2 (default 2). `--pause-on-failure` disables recovery. Ambiguous submissions, safety concerns and exhausted attempts require human review via `BLOCKED_PRE_DISPATCH` and the configured alerts. Restarting the daemon loads these rules.
4. **Zero-Token Wait & Self-Healing Watchdogs**: Daemon monitors all `active_run_ids` with 0 LLM tokens:
   - Auto-drains `queued_idle` queues (`--resume-run`);
   - **Dual-Signal Stall/Hang Watchdog** (`--stall-minutes 25`, `--stall-confirm-polls 2`): detects deadlocked/hung jobs ONLY when BOTH job directory files are silent AND assigned GPU utilization stays `<= 2%` across consecutive polls, kills ONLY the stalled job and sends the event for diagnosis.
   - **Bounded repairs** inspect the final exception and the actual failed jobs. Ordinary code, import and native-module lookup failures in registered Stage-A jobs can enter Repair. For small smooth convex binary logistic fits, include a versioned copy of `scripts/convex_logistic.py` in the job. On finite failed L-BFGS-B termination or high residual, independently solve and verify with bounded damped Newton within the original iteration budget. Use fit-only data, unchanged objective, penalty, box constraint, gradient and tolerance. Record both statuses, before/after objective and residual, and run synthetic checks. Reject failed verification, nonfinite values or unmatched objectives. Legacy finite near-stationary abnormal stops can enter bounded Stage-A diagnosis. Never infer convergence solely from the reported gradient. Preserve reference inner fold tie order across CPU architectures. Verify the cause, preserve the evaluation and retry only failed job IDs. Normal lineage or hash records alone do not block recovery. `--max-repairs-per-run 2` also caps each node across replacement run IDs. Unknown assertions, integrity or leakage concerns, OOM, dead or stalled jobs, numerical divergence, Stage B and exhausted budgets require review. Never relax a check or change training settings to pass a retry.
   - **Silent NaN/Inf Early-Kill Watchdog** (`--nan-kill-lines 5`): catches non-exiting `loss=nan/inf` runaway loops early without ever early-stopping slow/grokking convergence;
   - **Codex Timeout Auto-Retry** (`--codex-timeout 1800`, `--max-codex-retries 1`) + post-turn deterministic eval SHA256 & GPU-quota kill-switch.
5. **Curated GitHub Sync**: Refreshes `repo/research/{TREE,PROTOCOL,EXPERIMENTS,DECISIONS}.md` on `research/log` via temporary NAS `git worktree` without disturbing `main`.

### Interactive Exploration Tree & HITL Workbench (`web_ui.py`)

Inspect the live solution tree, compare node schemes/slices/longitudinal curves, browse the bottom Reserve Pool (`PARK` / `revisiting` / `evicted`), promote candidates (`设为探索方向`), or submit binding Human-in-the-Loop directives stored in `.autoresearch/human_directives.json` (auto-injected at highest priority into the next wave's Critic/Strategy/Builder turns):
- **From Mac (via SSH to `gpu-ctrl` NAS, zero port forwarding)**:
  `python3 ~/.codex/skills/ccf-autoresearch/scripts/web_ui.py --projects-root /mnt/nas/projects --open`
- **Directly on `gpu-ctrl` (`tmux`, direct NAS)**:
  `python3 ~/.codex/skills/ccf-autoresearch/scripts/web_ui.py --projects-root /mnt/nas/projects --host 127.0.0.1 --port 8765` *(or `--host 0.0.0.0 --token <secret>` for LAN access)*.
- CLI directive management: `python3 scripts/research_state.py hitl --project-dir <dir> --action list|add|cancel ...`.

## Output Contract

Report concise, high-signal summaries only:
- **Alert channels**. On launch or resume, report verified controller-side self-email status (configured events & host) and optional Mac desktop watcher status/cutoff, or the specific reason any channel is unavailable.
- **Tree & Per-Slice Champions**: Active frontier nodes, stages (`A`/`B`), longitudinal `EXTEND` trends, and which nodes lead individual diagnostic slices.
- **Gate & Fidelity Status**: Concrete Stage-A / scaling-slope evidence unlocking any Stage-B batch, and fidelity verification status before any Tier-1 `KILL`.
- **Serendipity / Reframe Alerts**: Any unexpected secondary-axis breakthroughs or universal SOTA flaws surfaced.
- **NAS & GitHub Pointers**: Exact NAS paths (`tree.json`, `summary.md`, `reviews/`) and synced `research/TREE.md` branch.
