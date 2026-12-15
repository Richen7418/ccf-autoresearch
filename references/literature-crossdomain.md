# Cross-Domain Literature & Problem-Focused Prior-Work Protocol

Ordinary autoresearch agents get trapped in local tweaks because they only read papers from the exact same narrow task. Real CCF-A breakthroughs often come from **identifying a real unsolved problem/bottleneck** and borrowing, adapting, or improving a clean mathematical/algorithmic mechanism from an adjacent domain.

## 1. Core Philosophy: Problem-Focused Novelty (Do NOT Over-Reject Borrowed Methods)

- **Prior-work checks focus primarily on the PROBLEM being solved**, NOT harshly penalizing methodological inspiration:
  - Ask first: *Is the specific problem / failure mode / regime we are targeting already cleanly solved by prior work?*
  - **Borrowing, adapting, and improving methods from other domains or earlier papers is ENCOURAGED!** Many CCF-A best papers adapt a known principle (e.g., optimal transport, spectral regularization, bilevel reweighting, masked modeling, conformal calibration) with targeted improvements to crack a stubborn bottleneck in a new setting.
- **Empirical-Evidence-First Rule**: Never let a superficial keyword match on arXiv veto an idea that already showed strong empirical or diagnostic signal in our own experiments. If a superficially similar paper exists, check three concrete questions before abandoning anything:
  1. Does it actually address our **exact bottleneck / failure regime**?
  2. If we implement or compare against its core mechanism directly, does it actually solve our diagnostic failure slices?
  3. Can we cleanly **improve, simplify, or combine** it into a stronger unified solution?

## 2. When to Trigger Literature Mining

Trigger mining at three deliberate moments (not blindly every wave):
1. **Project Kickoff (Wave 0/1)**: Map the last 2-3 years of CCF-A SOTA on the target problem and identify open bottlenecks/reviewer pain points.
2. **Bottleneck-Driven Pivot (`PIVOT` verdict or Strike >= 2)**: When diagnostics expose a stubborn failure mode that local ideas fail to resolve.
3. **Pre-Stage-B Positioning Check**: Before running heavy Stage-B campaigns, confirm exact SOTA baselines to include and sharpen the problem-level differentiation for the paper story.

## 3. Dual-Channel Complementarity (Script + Codex Native Search)

Use both channels intentionally:
- **Structured Script (`scripts/lit_search.py`)** -> persists clean JSON + Markdown caches directly onto NAS (`.autoresearch/literature/`):
  - `arxiv`: Bulk retrieval across `cs.CV`, `cs.LG`, `cs.CL`, `cs.AI`.
  - `s2` (Semantic Scholar with automatic OpenAlex relevance fallback on HTTP 429): Citation counts, venues, and citation/reference hopping (`--paper-id` `--hop citations|references`).
  - `openreview`: Search ICLR / NeurIPS / ICML submissions **and reviewer critiques (`--with-reviews`)** to spot unsolved reviewer concerns and expected ablations.
  - `github` (`gh` CLI): Find official SOTA repos, pinpoint core 50-150 line operator implementations (`--mode code`), and mine Closed Issues (`--mode issues`) for undocumented stability tricks.
- **Codex Native Web Search**: Supplements with fresh project pages, leaderboards, blog posts, and recent conference highlights.

All distilled findings from both channels MUST be saved onto NAS (`.autoresearch/literature/inspiration_cards.md`); never save PDFs or caches on the local Mac.

## 4. The 3-Step Cross-Domain Analogy Method

### Step 1: De-Domainize the Observed Bottleneck
Translate the failure mode observed in `diagnostics.json` into **domain-agnostic ML/math language**:
- *CV/Multimodal symptom*: "Small objects / tail classes lose gradient signal during joint training" -> *Abstract bottleneck*: `gradient magnitude imbalance`, `long-tail logit adjustment`, `bilevel sample reweighting`, `pareto multi-objective optimization`.
- *Multimodal symptom*: "VLM relies on language prior and ignores fine-grained image patches" -> *Abstract bottleneck*: `shortcut learning`, `modality laziness / modality competition`, `mutual information maximization`, `counterfactual causal intervention`.
- *Optimization/ML symptom*: "Fast early fit followed by representation collapse, slow grokking, or OOD degradation" -> *Abstract bottleneck*: `neural collapse`, `spectral/rank regularization`, `flat minima / sharpness-aware minimization`, `grokking / weight-decay phase transition`.

### Step 2: Dual-Track Search
1. **Track A — Problem & Baseline Audit (Near-Field)**:
   - Query arXiv + OpenReview + GitHub with task/problem-specific terms to see how well the target problem is currently solved and collect strong baselines.
2. **Track B — Cross-Domain Mechanism Mining (Adjacent-Field)**:
   - Query arXiv + S2/OpenAlex using the **de-domainized bottleneck terms** across neighboring areas (CV <-> NLP <-> RL <-> Graph <-> Diffusion <-> Optimization <-> Robustness/Security).
   - Actively look for mechanisms we can **adapt and improve** cleanly (1 core equation / <= 60 lines of core logic).

### Step 3: Mandatory Inspiration Card (Saved via `lit_search.py add-card`)

Distill candidate inspirations into `.autoresearch/literature/inspiration_cards.md`:
- **Source & Domain Origin**: Link, venue/year, original subfield.
- **Target Problem Gap**: Why existing near-field methods still leave our diagnostic failure slice unsolved.
- **Core Mechanism & Planned Improvement**: Essence of the borrowed principle (<= 3 lines) + how we adapt/improve it for our problem (not blind copy-paste).
- **Mapping to Our Failure Slice**: Explicit link to `diagnostics.json` evidence.
- **Minimal Stage-A Diff & Calibration**: Smallest clean implementation (~20-100 LOC) + whether a 3-point native LR/temperature calibration bracket or coupled companion component is needed.
- **Key Risk / Convergence Note**: Potential delayed convergence / grokking or scale-inversion sensitivity to watch for.

## 5. GitHub Code Distillation Rules

- **Never vendor whole third-party repositories** or install fragile dependency trees into the NAS research repo.
- Re-implement the clean mathematical/algorithmic core in the repo's native style.
- Inspect Closed Issues/PRs of reference SOTA repos for known numerical traps (bf16/fp16 overflow, DDP sync bugs, normalization ordering, seed sensitivity) and log them in `journal.md`.
