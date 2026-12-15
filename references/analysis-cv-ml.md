# CV / Multimodal / ML Experiment Analysis, Grokking & Serendipity Protocol

An autonomous loop only discovers breakthroughs when post-experiment analysis looks far beyond a single scalar metric. Every run on NAS MUST emit compact structured diagnostics remotely (`$RGO_JOB_DIR/diagnostics.json`) so the Critic and Researcher can detect **delayed breakthroughs (silent pre-grokking)**, **scale trends**, **silent implementation bugs**, and **serendipitous secondary-axis discoveries**.

## 1. Dual Remote Output Contract (Written on NAS in `$RGO_JOB_DIR`)

All aggregation runs **remotely on the GPU server / NAS** (`remote_gpu.py aggregate`); never pull raw checkpoints, feature tensors, or massive logs back to Mac.

1. **`$RGO_JOB_DIR/metrics.json`** (Scalar scoreboard):
   ```json
   {
     "primary_metric": 0.784,
     "val_loss": 0.612,
     "train_loss": 0.041,
     "epochs_completed": 100,
     "best_epoch": 94,
     "peak_vram_gb": 18.4,
     "wall_time_min": 42.5,
     "seed": 42
   }
   ```
2. **`$RGO_JOB_DIR/diagnostics.json`** (Compact aggregated diagnostic report, <= 25 KB JSON):

   - **A. Full Convergence & Silent Pre-Grokking Trajectory (MANDATORY)**
     - `trajectory`: 8-12 evenly spaced checkpoints + final 3 checkpoints: `[{epoch, train_loss, val_loss, primary_metric, val_margin, grad_norm_p95, weight_norm, effective_rank}]`.
     - `late_slope`: Trend of `primary_metric` over the last 20% of epochs (`improving | flat | degrading | oscillating`).
     - `continuous_proxy_late_slope`: Trend of continuous surrogates (`val_loss`, classification `val_margin`, or cross-modal positive-negative cosine gap) over the last 20% of epochs (`improving | flat | degrading`). **Crucial**: discrete `acc/mAP` often stays completely flat right before crossing a decision threshold while continuous `val_loss` / `margin` improves steadily!
     - `weight_norm_change_pct`: Relative change in parameter L2 norm over the last 20% of epochs (e.g., `-0.08` for an 8% decay). In classic **Grokking cleanup phases**, `train_loss` is near zero and `val_acc` is completely flat while `weight_norm` steadily decays or `effective_rank` shifts before a sudden validation jump!
     - `rank_change_pct`: Optional relative drift in representation effective rank over the last 20% of epochs.
     - `grokking_signals`: `{"suspected": true/false, "note": "..."}`.
     - `stability`: `{"nan_steps": 0, "loss_spikes": 0, "grad_clip_rate": 0.02, "catastrophic_collapse": false, "target_module_grad_norm": 0.14}` (non-zero `target_module_grad_norm` helps catch silent dead-branch / detached-gradient bugs!).

   - **B. Named Slice Metrics (`slice_metrics` — Feeds Per-Slice Champions Table)**
     Always output a flat numeric dict `slice_metrics` of key sub-slices so `research_state.py` can automatically track which branch wins each slice and spot **Cross-Branch Synthesis (`A x B`)** opportunities:
     - *CV*: `head_acc`, `medium_acc`, `tail_acc`, `small_ap`, `medium_ap`, `large_ap`, `ece`, `ood_acc`.
     - *Multimodal / VLM*: `modality_gap`, `visual_ablation_drop` (larger drop = genuinely uses vision, less language shortcut!), `text_ablation_drop`, `fine_grained_acc`, `compositional_acc`.
     - *ML Algorithms*: `id_acc`, `ood_acc`, `noisy_label_acc`, `steps_to_95pct_peak`.

   - **C. Serendipity / Unexpected Secondary-Axis Shifts (`serendipity`)**
     Explicitly check whether ANY secondary axis moved dramatically even if `primary_metric` was flat or slightly negative:
     - Examples: OOD accuracy jumped >= +3%, calibration error (ECE) dropped >= 25%, convergence speed / VRAM improved >= 2×, tail accuracy jumped >= +4%, or a universal failure mode across ALL baselines was exposed.
     - If detected, record `serendipity: {"detected": true, "axis": "...", "magnitude": "...", "note": "..."}` and pass `--serendipity-note` to `research_state.py record-result` so the run is protected from strikes!

## 2. Anti-Cheating, Fidelity & Statistical Rigor Checklist

1. **Eval Integrity Lock**: Run `research_state.py verify-eval` to ensure locked evaluation scripts and split files match their baseline SHA256 hashes.
2. **Silent Implementation Bug Sanity Check (Before Blaming the Idea!)**:
   - Inspect `stability.target_module_grad_norm` (is the new module actually receiving non-zero, non-exploding gradients?), loss scale balance (is the new loss term 1000× too small or 1000× too large relative to main loss?), and DDP sync correctness.
   - If a promising Tier-1 mechanism produces a flat/zero delta, verify it on a **1-minute synthetic/toy sanity test** where the mechanism *must* win by construction before declaring the idea falsified!
3. **Paired Comparison & Calibration Fairness**:
   - In `Stage-A`, pair seeds and data subsets with `baseline_stage_a`, while allowing a 3-point native LR/temperature bracket for genuinely new Tier-1 losses/optimizers so they aren't starved at the old baseline's hyperparams.
   - Require multi-seed confirmation (≥ 3 seeds, mean ± std) for `Stage-B` main-table claims.
4. **Simplicity Bias**: Prefer the simpler variant whenever two designs tie within noise across primary *and* secondary diagnostic slices.

## 3. Mandatory Prediction Calibration (Write to `journal.md`)

After every completed wave, append a concise entry to `.autoresearch/journal.md` answering 5 questions:
1. **Pre-registered vs. Observed**: Did the targeted error slices and continuous dynamics move as predicted?
2. **Full & Silent Pre-Grokking Check**: Did the curve truly converge across discrete metrics, continuous loss/margin, *and* weight/rank dynamics? (Compare longitudinal `run_history` if extended.)
3. **Fidelity & Hyperparam Sanity**: Any sign of silent code bug, dead gradients, or uncalibrated loss/LR scale?
4. **Serendipity Scan**: Did anything *unexpected* happen on OOD, calibration, efficiency, or specific slices?
5. **Actionable Evidence for Next Wave**: Concrete clue guiding Critic routing (`DEEPEN/EXTEND/DIAGNOSE/PIVOT/KILL/REFRAME`) or cross-domain search.
