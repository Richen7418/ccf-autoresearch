# Exploration & Tree-Search Protocol (CCF-A Edition)

This protocol prevents autonomous agents from collapsing into greedy single-branch hyperparameter tuning ("Kaggle hill-climbing") **while also preventing false-negative premature kills** of high-ceiling, slow-blooming, scale-dependent, or coupled scientific breakthroughs.

## 1. Three-Tier Hypothesis Taxonomy (Separating Calibration From Trick-Stacking)

Before editing code or launching GPUs, pre-register every candidate node in `tree.json` with an explicit `tier`:

| Tier | Scope | Examples | CCF-A Value & Quota |
|---|---|---|---|
| **Tier-1 (Paradigm / Mechanism — Including Principled Coupled Pairs)** | Problem formulation, training objective, representation geometry, architectural inductive bias, theoretical/algorithmic principle, or **co-dependent dual mechanisms `(A+B)`** | New alignment loss targeting modality gap; spectral/gradient-conflict solver; MAE-style `(high mask + asymmetric decoder)` pair; causal regularizer | **Primary focus (>= 60% of waves)**. Worth a core Method section. |
| **Tier-2 (Core Component)** | Necessary design choice, cross-branch synthesis (`dir_A x dir_B`), or ablation variant directly supporting an active Tier-1 mechanism | Choice of conditioning input for a Tier-1 module; dynamic vs. static schedule required by the mechanism; cleaner simplification of a Tier-1 idea | **Supporting focus (~25-35%)**. Must tie explicitly to a Tier-1 story. |
| **Tier-3 (Add-On Engineering Trick)** | Unrelated auxiliary hacks bolted on for minor scalar bumps | Stacking EMA + CutMix + MixUp + TTA without conceptual link to the bottleneck | **Strict ceiling (<= 15%, NEVER 2 consecutive waves)**. |

### Critical Distinction: Native Mechanism Calibration Is NOT Trick-Stacking
- Many genuine `Tier-1` mechanisms change gradient scale or optimization geometry (e.g., new losses, InfoNCE temperatures, spectral penalties, grokking-inducing weight decay, new optimizers). Evaluating them *only* at the old baseline's tuned LR/WD causes false-negative "starvation".
- **Standard Rule**: When testing a brand-new `Tier-1` mechanism in Stage-A, running a **3-point log-scale native calibration bracket** (e.g., `0.3x, 1x, 3x` LR or temperature/WD across 3 parallel idle GPUs) is **encouraged as part of the Tier-1 pilot** (record via `--calibration-bracket`). Do NOT classify this as forbidden Tier-3 trick-stacking!

### Principled Coupled Hypotheses `(A + B)` vs. Unrelated Trick Bundling
- **Forbidden**: Bundling 3 unrelated tweaks (e.g., changing optimizer + adding CutMix + changing norm) where attribution is impossible.
- **Allowed & Encouraged**: When theory predicts **A alone hurts and B alone hurts, while `(A+B)` together unlocks the mechanism** (e.g., strong regularization paired with capacity/schedule adaptation, or contrastive loss paired with learnable temperature/queue), pre-register **`(A+B)` as ONE atomic Tier-1 mechanism** (`--coupled-components "A,B"`), test `(A+B)` together first in Stage-A, and run subtraction ablations (`w/o A`, `w/o B`) *after* `(A+B)` demonstrates signal!

## 2. Pre-Registration Contract (Mandatory Before Dispatch)

Every new node added via `research_state.py add-node` MUST record:
1. **Target Bottleneck**: Exact failure mode or diagnostic slice from prior `diagnostics.json` / `journal.md`.
2. **Mechanism Hypothesis**: 1-3 sentences explaining *why* this intervention addresses the bottleneck.
3. **Expected Behavioral Signature**: Which specific error slices, continuous proxy metrics, or training dynamics should move.
4. **Falsification Criterion**: Concrete outcome that falsifies the mechanism *after* ruling out unconverged epochs, hyperparam starvation, and silent bugs.

## 3. Solution Tree Search & Cross-Branch Synthesis

1. **Wave 0 — Fair Baseline Lock**: Reproduce unmodified baseline (`Stage-A` first, then `Stage-B` baseline when needed). Measure seed variance and lock evaluation/split file SHA256 hashes in `spec.json`.
2. **Wave 1 — Orthogonal Breadth Seeding**: Spawn **2-4 orthogonal Tier-1 root directions** directly under `baseline` (e.g., Representation/Architecture, Objective/Optimization, Data/Alignment/Sampling).
3. **Cross-Branch Complementarity Check (Before Pivoting!)**:
   - Always inspect the **Per-Slice Champions** table printed by `research_state.py summary`.
   - If Branch A wins `tail_acc` while Branch B wins `head_acc` or `OOD`, test a **Cross-Branch Synthesis (`A x B`)** Tier-2 node before discarding both branches!
4. **Stagnation & Forced Pivot Rule (Strike Counter)**:
   - Strikes increment ONLY for converged, fidelity-verified, non-serendipitous negative runs (NEVER on `EXTEND`/unconverged runs, infra crashes, or serendipitous secondary-axis breakthroughs).
   - If a branch hits `Strike >= 2` after ruling out unconverged epochs and implementation bugs, trigger `PIVOT` -> cross-domain literature mining (`references/literature-crossdomain.md`) -> new Tier-1 root from an appropriate ancestor.
5. **Lazy Reserve Pool (`PARK` -> `reopen-node`) — Active Frontier First**:
   - When a candidate shows localized slice strength (`slice_highlight`), high variance from limited seeds/samples (`underpowered_sample`), or positive mean trend (`positive_mean_trend`) while stronger active branches deserve immediate GPUs, Critic parks it via `PARK` (Top-5 ranked pool).
   - **Do NOT touch the Reserve Pool while active frontier branches still have live exploration work** (`summary` hides parked details automatically to prevent distraction).
   - Once the active frontier is exhausted (or new evidence explicitly satisfies a node's `reopen_trigger`), `summary` auto-expands the Reserve Pool; revive the strongest candidate with `research_state.py reopen-node --node-id <id> --rationale "..."` for **one decisive re-evaluation** (add seeds, upgrade backbone, or synthesize `A x B`). Reopened nodes (`revisit_count == 1`) cannot be re-parked.
6. **Periodic Simplicity & Hitchhiker Ablation**:
   - Whenever a branch accumulates **3+ kept modifications**, schedule a subtraction ablation wave to prune any "hitchhiker" additions that carry no statistically real weight.

## 4. Two-Stage Compute Funnel Without Epoch Truncation or Scale Blindness

- **Stage-A (Small-Scale Pilot / Fast Falsification & Scaling-Slope Probe)**:
  - **HOW to scale down**: Reduce *problem width* (stratified data subset, lighter reference backbone, single paired seed, or focused diagnostic sub-benchmark).
  - **HOW NOT to scale down**: **Do NOT artificially chop training epochs.** Allow full convergence so slower-converging regularizers and grokking phase transitions can emerge. Early-stop ONLY on unambiguous catastrophic collapse (NaN/Inf, divergence, degenerate constant outputs, OOM).
  - **Epoch Extension (`EXTEND`)**: Whenever `best_epoch` is near the end, continuous loss/margin is still falling, OR silent pre-grokking precursors (`weight_norm` / rank drift under saturated train loss) appear, resume from the saved NAS checkpoint with more epochs (recorded chronologically in `run_history`).
  - **Scale-Inversion Protection (Scaling-Slope Probe)**: If a high-ceiling Tier-1 mechanism (e.g., ViT-like, MoE, large-negative contrastive, low-inductive-bias regularizer) trails slightly at tiny scale (`S0`) because the mechanism is capacity- or data-regime-dependent, run a cheap **2-point or 3-point Scaling-Slope Probe** (e.g., `10% -> 25%` data or `tiny -> small` backbone or `B=64 -> B=256`). If the gap vs. baseline narrows monotonically with scale (positive relative scaling slope) and internal diagnostics match theory, record `--scaling-evidence` to unlock Stage-B!

- **Stage-B (Large-Scale / Full-Benchmark / Multi-Seed Batch)**:
  - Codex may autonomously trigger Stage-B **only after** `research_state.py check-stage-b --node-id <id>` returns exit code `0` (verified via primary gain, targeted slice evidence, OR scaling-slope evidence + eval integrity + Critic `DEEPEN`).
  - Pack parallel Stage-B jobs (full scale, multi-seed mean ± std, SOTA baselines, full ablations) into `jobs.json` for `remote_gpu.py dispatch --jobs-file`.
