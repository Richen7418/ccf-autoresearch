# Aggressive policy

Use this path only for projects whose user chose aggressive. Keep the same shared compute, fidelity, budget, logging, safety and notification guards. Treat previously used test panels as development data once authorized. Never expand access implicitly.

## Discovery and Stage E

Explore broadly. Read exploration-ccfa.md for mechanism design. Aim for two distinct method families per five exploration waves. After three screened waves without meaningful signals, search beyond the current literature and propose a falsifiable alternative. The percentages in policies/aggressive.yaml guide the mix of new mechanisms, incubation, cross-branch hypotheses, high-risk work and refutation. Adjust with explicit evidence. Pass --method-family and --exploration-track to add-node. Do not count renamings as diversity.

The discovery Critic looks for opportunity, including a single source, slice, secondary metric or unexpected efficiency gain. Protect non-collapsed candidates with secondary-metric/slice gains via Pareto Protection: grant `INCUBATE` when active focus lineages `< max_active_focus` (`3`), or `PARK` into the bounded Reserve Pool (`cap=8`, max `1` auto revisit) when focus slots are full. Do not permanently `KILL` them without `--pareto-override-reason`. Record EXPLORE on a completed Stage A node with --fidelity-verified after checking implementation and data. Source gains and formal DEEPEN approval are unnecessary for a cheap development screen. Use the original seven verdicts for other decisions. Never certify unverified fidelity. When `max_gpus >= 2`, batch-approve ready candidates/ablations in the same Critic turn so Builder packs idle GPUs in parallel and prioritizes any `starved_p0` lineage (`wait >= 2` waves) ahead of screening queues.

Run research_state.py check-stage-e with the project flags, --node-id and --domains comma-separated. Require success, pre-register the frozen inference path and paired comparisons, and use the project's separate Stage E adapter and append-only ledger. Screen all authorized panels together on identical examples per source, preserve every attempt, and reuse frozen outputs. Do not write development results into the source metric. Do not tune, train or calibrate on development data. No large-scale training, multi-seed experiments or confirmation panels through this route. Where no development panel is authorized, stay inside source experiments.

Stage E is a side evaluation of an existing source node. Track stage_e metadata, domain and source deltas and signal history separately. Specify panel membership, metric directions, thresholds and uncertainty in each charter. A positive signal is a reason to test a hypothesis. Assess discordant results and selection bias explicitly. Use INCUBATE for conditional improvements, up to three new descendant experiments per grant lineage. A high-risk idea can receive a fidelity diagnostic, native calibration and a mechanism revision before dismissal. Stop on decisive refutation. No automatic publication claims.

## Validation and confirmation

The mechanism Critic tests competing explanations, matched ablations, negative transfer and repeatability. Stage B retains check-stage-b and independent DEEPEN approval. Use gatekeeper-critic.md for formal decisions. The publication Critic evaluates all attempts, power, uncertainty, matching and generalization.

Stage C is a separate one-time protocol. Close selection, collect fresh user-authorized domains disjoint from all development history, freeze inputs, method identities, metrics and reporting in .autoresearch/confirmation_plan.json. Require independent review and user authorization. The reviewed .autoresearch/confirmation.json must contain node_id of the completed B node, domains in order, authorized_by_user, independent_approval and selection_closed set to true, plan_sha256 and status frozen. Run check-stage-c with the project flags, --node-id and --domains. Record consumption before a single authorized evaluation and then stop. Do not claim independent validation without this evidence. If no new independent data is authorized, finish with exploratory results only.


## Planning and exploration

Apply [planning and memory](planning.md). Keep the 40/25/15/10/10 mix as soft evidence-driven targets. A ready screen can bypass local planning. It cannot suppress review for a breakthrough, three newly stagnant screens, or the five-wave innovation cadence. Protect diverse source hypotheses, the high-risk path, and refutations. A card or a signal never authorizes an experiment by itself.
