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

Run continuous, rigorous, publication-grade autonomous research loops for CCF-A venues (CVPR, ICCV, ECCV, NeurIPS, ICML, ICLR, AAAI, TPAMI, ACM MM). **Recommended control host: a Linux GPU/NAS server** (with NAS mounted directly, e.g. `/mnt/nas`, running the daemon inside `tmux` for 24/7 autonomy even when your laptop sleeps, while dispatching GPU experiments cluster-wide across all idle GPUs via `$remote-gpu-orchestrator`). Zero project files are stored on the local laptop/Mac.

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
6. **Mission Charter Validation & Explicit User Launch Gate (5 Mandatory Items)**: NEVER write an unvalidated `mission.md` or launch `research_daemon.py` using guessed defaults! Before persisting anything to NAS or launching:
   - Run **Phase -1 (`validate-mission`)** to check the user's Mission Charter (frontmatter + body) for 🔴 **Red Blockers** (placeholders, Mac/tmp paths, missing NAS paths/eval locks/Stage-A&B scope, missing or conflicting 5 launch items) and 🟡 **Yellow Quality Warnings** (missing diagnostic slices, missing forbidden boundaries, missing multi-seed Stage-B rigor, or Stage-A short-epoch caution);
   - Present missing/ambiguous items with concrete fill-in options and **discuss any open questions with the user BEFORE writing `mission.md` to NAS**;
   - Explicitly confirm ALL 5 mandatory launch items: (1) **Validated Mission Charter (`mission.md`)**, (2) **`--max-gpus <K>`**, (3) **`--max-hours <H>` and/or `--max-waves <N>`**, (4) **target GitHub repo (`--github-repo <owner/repo|url>` or explicit `none`)**, and (5) **reasoning compute tier (`--profile economy | balanced | research-max` or uniform `--reasoning-effort`)** — `research_daemon.py` programmatically re-validates `mission.md` and rejects launches with any Red blocker or parameter mismatch!
7. **Lazy Reserve Pool (`PARK`) — Active Frontier First**: Promising but non-urgent candidates (strong local slice highlight, underpowered sample/seeds, or positive mean trend while a stronger main branch runs) are parked via `PARK` (`--park-reason`, `--reopen-trigger`, Top-5 cap). While the active frontier still has live work, the Reserve Pool stays hidden in `summary` so focus never fragments; when the active frontier is exhausted (or new evidence matches a `reopen_trigger`), it auto-expands for a **single decisive revisit** (`reopen-node`, `revisit_count <= 1`, never re-parked).
8. **Event-Driven Continuity Over Self-Scheduled Cron**: Never create self-pinging cron timers inside a long chat session. Use `scripts/research_daemon.py` for zero-token monitoring (tracking concurrent `active_run_ids` lists so partial-batch repairs never orphan healthy jobs), isolated fresh-context Critic/Planning/Builder turns routed by `--profile`, and curated GitHub sync (`research/log` branch; `main` pristine).
9. **Zero-token self-alerts without model polling**. Follow [alert setup](references/attention.md) for unattended launches and resumes:
   - **Primary (controller-side self-email, works when Mac sleeps/locks)**: `research_daemon.py` automatically sends zero-token SMTP self-alerts via `scripts/notify_email.py` whenever private credentials exist at `~/.config/ccf-autoresearch/email.env` (outside the skill/git repo; default events: `needs_confirmation`, `unexpected_stop`, `finished`, `deadline`; pass `--no-email-notify` to opt out). Emails go **strictly to the user's own configured address** with concise summaries only (never raw secrets, never third parties).
   - **Optional complement (Mac desktop watcher)**: When launched from an awake Mac, you may also run `scripts/attention_mac.py` for local macOS notifications/dialogs using read-only SSH checks.
   - No scheduled model turns, unattended replies, third-party messages, or recurring model costs for monitoring. Normal research turns still use the model. Respect opt-outs and the campaign deadline.

## Modular Protocols (Read Only What Current Phase Needs)

- **Mission Charter Template (Project Kickoff)**: Use [references/mission-template.md](references/mission-template.md) to capture the user's brief into NAS `<project_dir>/.autoresearch/mission.md` before Wave 1 so every isolated Critic/Builder turn honors exact paper goals, NAS paths, and hard constraints.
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
     --write-to-nas <<'EOF'
   <confirmed mission.md>
   EOF
   ```
   *(Pass `--strict` if you also want Yellow warnings to block persistence; `research_daemon.py` automatically runs live Mission Charter validation at startup—blocking on Red blockers and printing Yellow warnings prominently, or blocking on Yellow too when `--strict-mission` is passed.)*

### Phase 0: Initialize NAS Project Contract (Once Per Project)

```bash
python3 scripts/research_state.py init \
  --project-dir /mnt/nas/projects/<name> \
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

**Mandatory Pre-Launch Confirmation**: Before starting `research_daemon.py`, verify the user has **explicitly confirmed ALL 5 items**: (1) Mission Charter (`mission.md`), (2) `--max-gpus <K>`, (3) `--max-hours <H>` and/or `--max-waves <N>`, (4) target GitHub repository (`--github-repo <owner/repo|url>` or explicit opt-out), and (5) reasoning compute tier (`--profile economy | balanced | research-max`, or explicit uniform `--reasoning-effort`). If any item is missing, ask the user first—`research_daemon.py` programmatically rejects launches missing GPU cap, duration/wave budget, reasoning tier, or unconfirmed GitHub repo (when `--sync-github` is enabled)!

Always map user launch preferences explicitly to `research_daemon.py` flags before starting the daemon in `tmux`:
- Failure handling for authorized unattended campaigns defaults to bounded Stage-A engineering repair. Use the built-in policy directly. Omit `--pause-on-failure` unless the user or applicable rules require read-only diagnosis. Respect stricter project restrictions and existing authorizations. A standalone request to diagnose a failed run grants no repair permission. Use `--approved-repair-run <run_id>` only with explicit approval for that run.
- Max concurrent GPUs (**REQUIRED**): `--max-gpus <K>` (enforced both in Builder/Repair prompts and by post-turn daemon kill-switch).
- Duration / waves (**AT LEAST ONE REQUIRED**): `--max-hours <H>` (e.g. `12`) and/or `--max-waves <N>` (e.g. `6`).
- Target GitHub repository (**REQUIRED if syncing**): `--github-repo <owner/repo|url> --sync-github` (verified against `origin` before pushing to `research/log`; omit `--sync-github` if user opts out).
- Reasoning compute tier (**REQUIRED — ask the user!**): map 省钱档 -> `--profile economy`, 均衡档 -> `--profile balanced`, 科研旗舰档 -> `--profile research-max`. (Only use `--reasoning-effort <level>` instead of `--profile` if the user explicitly asks for one uniform effort across every stage.)
- Fast acceleration on/off: **default standard tier `--service-tier ""`** (saves 33%–50% token/credit cost during unattended multi-hour GPU runs); pass `--service-tier priority` ONLY if the user explicitly requests fast interactive acceleration.
- Self-email alerts (auto-enabled on the Linux control host when `~/.config/ccf-autoresearch/email.env` is configured): sends zero-token QQ/SMTP self-emails on human-review pauses, unexpected stops, deadline cutoff, and clean completion (pass `--no-email-notify` to disable for a run, or `--email-events needs_confirmation,unexpected_stop` to restrict events).

```bash
# Run inside tmux on your Linux control host (direct NAS mount):
python3 ~/.codex/skills/ccf-autoresearch/scripts/research_daemon.py \
  --project-dir /mnt/nas/projects/<name> \
  --max-gpus <USER_SPECIFIED_GPUS> \
  --max-hours <USER_SPECIFIED_HOURS> \
  --github-repo "<USER_CONFIRMED_OWNER/REPO>" \
  --model gpt-6.3-astra \
  --profile <USER_SELECTED_TIER: economy|balanced|research-max> \
  --poll-interval 180 \
  --sync-github
```
*(When running directly inside `tmux` on a Linux server with NAS mounted, `--codex-mode` auto-defaults to `local` using that host's `~/.codex/config.toml` provider—pass `--model ""` to inherit your configured default model. If invoked from macOS, `--codex-mode` defaults to `remote` on the configured control server (`--server` / `$CCF_AR_CONTROL_SERVER` / first reachable `codex`-tagged host in `cluster.json`) so nothing runs or persists on Mac; pass `--codex-mode local` on macOS only if you want to use your local macOS Codex quota while keeping 100% project files on NAS and keeping the Mac awake.)*

**After dispatch, before leaving the launching chat**, complete [the alert setup](references/attention.md): verify controller-side self-email status (`python3 scripts/notify_email.py --check` on the control host) and optionally start/verify the Mac desktop watcher if desired. Record which alert channels are active and when checks stop. Do not claim a live alert on the basis of a tmux session alone.

### Reasoning Compute Tiers (Token-Optimized Per-Stage Dynamic Effort Routing)

| 研究阶段 (Research Stage) | 🟢 `economy` 省钱档 | 🔵 `balanced` 均衡档 | 🟣 `research-max` 科研旗舰档 |
|---|---|---|---|
| 战略探索 + 跨领域文献 + 核心 Idea + 理论推导 (`strategy`，单回合合并) | Medium | XHigh | **Ultra** |
| 关键科学裁决 Critic (`critic`：晋级 Stage-B / `KILL` / `PIVOT` / `REFRAME`) | High | XHigh | **Max** |
| 轻量复核 Critic (`critic_light`：未收敛续跑 / 全崩溃 / 基线兜底) | Medium | High | High |
| 核心算法实现 & 实验设计 (`core`，与设计合并零额外回合) | Medium | High | High |
| 常规代码编写 / 续跑 / 配置 Wiring (`routine`) | Low | Medium | Medium |
| 首次工程 Debug / OOM / NaN 初修 (`debug`) | Low | Medium | Medium |
| 最终模拟多审稿人评审 (`final`，仅 `--final-review-only`) | High | XHigh | **Ultra** |
| GPU 监控、指标聚合、证据打包、`verify-eval`、纯 Baseline 首跑快通 | **0 Token** | **0 Token** | **0 Token** |

Use `python3 scripts/reasoning_profiles.py` to inspect presets offline. **Token-saving mechanics across all 3 tiers**:
- **Zero redundant `analysis` or `design` turns**: Python auto-ingests NAS `metrics.json`/`diagnostics.json`, runs `verify-eval`, pre-fetches idle GPUs, and inlines compact `mission.md` + `summary` digests into prompts (eliminating ~50%–75% cold-start & file-re-read token overhead).
- **Zero-Token Baseline Fast-Track & Tiered Critic**: Unambiguous baseline-only waves auto-record at 0 tokens and jump straight to `strategy`; unconverged `EXTEND` / all-crash waves route to `critic_light` rather than burning `Max`/`XHigh`; sibling `PARK`/`KILL` verdicts never trigger `strategy` while active `DEEPEN`/`EXTEND`/`DIAGNOSE` work exists.
- **Cached Effort Fallback**: If a backend rejects `ultra`/`max`, `research_daemon.py` steps down along `ultra -> max -> xhigh -> high -> medium -> low` and caches the ceiling for the rest of the daemon run. Short advisory notes stay on NAS under `.autoresearch/runtime/notes/`.

Only when requested, add `--final-review-only` with the confirmed launch parameters on an idle project for one advisory review simulating three CCF-A reviewers + Area Chair. It exits without submitting experiments, changing verdicts, or pushing to GitHub.

### Wave Execution

Each wave executes minimal isolated fresh-context turns (2–3 turns/wave instead of 4–6):
1. **0-Token Aggregate, Auto-Ingest & Eval Lock Check**: Aggregates completed `active_run_ids`, reads `$RGO_JOB_DIR/{metrics.json,diagnostics.json}` directly into `tree.json` (detecting Silent Pre-Grokking & Serendipity), verifies eval SHA256 hashes, and builds a compact evidence packet. Unambiguous baseline-only waves fast-track directly to Step 3 with 0 Critic tokens.
2. **Single Tiered Critic (`critic` or `critic_light`)**: Receives the 0-token evidence packet + inlined summary/mission digest (no redundant `analysis` turn, no redundant `summary`/`verify-eval` tool calls). Enforces Pre-Kill Fidelity before `KILL`, checks Per-Slice Champions & Reserve Pool, records binding verdicts (`DEEPEN | EXTEND | DIAGNOSE | PARK | PIVOT | KILL | REFRAME`), and tags `[IMPL:routine]` or `[IMPL:core]`. On `REFRAME`, daemon pauses cleanly with a Discovery Alert.
3. **Conditional Unified `strategy` + Guarded `builder`**: Runs ONE unified `strategy` turn (literature mining + Reserve Pool check + core idea/theory + experiment plan) **only** on kickoff, `PIVOT`, `strikes >= 2`, exhausted frontier, `[NEW_IDEA]`, or all-`KILL`/`PARK` waves; `DEEPEN`/`EXTEND`/`DIAGNOSE` waves go straight to `builder` (at `routine` or `core` effort) with pre-inlined idle GPUs, pre-registering nodes (`job_id == node_id`), dispatching via `$remote-gpu-orchestrator` **without `--watch`** within `--max-gpus`, and exiting cleanly.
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
- **From Mac (via SSH to your Linux NAS control host, zero port forwarding)**:
  `python3 ~/.codex/skills/ccf-autoresearch/scripts/web_ui.py --projects-root /mnt/nas/projects --open`
- **Directly on your Linux control host (`tmux`, direct NAS)**:
  `python3 ~/.codex/skills/ccf-autoresearch/scripts/web_ui.py --projects-root /mnt/nas/projects --host 127.0.0.1 --port 8765` *(or `--host 0.0.0.0 --token <secret>` for LAN access)*.
- CLI directive management: `python3 scripts/research_state.py hitl --project-dir <dir> --action list|add|cancel ...`.

## Output Contract

Report concise, high-signal summaries only:
- **Alert channels**. On launch or resume, report verified controller-side self-email status (configured events & host) and optional Mac desktop watcher status/cutoff, or the specific reason any channel is unavailable.
- **Tree & Per-Slice Champions**: Active frontier nodes, stages (`A`/`B`), longitudinal `EXTEND` trends, and which nodes lead individual diagnostic slices.
- **Gate & Fidelity Status**: Concrete Stage-A / scaling-slope evidence unlocking any Stage-B batch, and fidelity verification status before any Tier-1 `KILL`.
- **Serendipity / Reframe Alerts**: Any unexpected secondary-axis breakthroughs or universal SOTA flaws surfaced.
- **NAS & GitHub Pointers**: Exact NAS paths (`tree.json`, `summary.md`, `reviews/`) and synced `research/TREE.md` branch.
