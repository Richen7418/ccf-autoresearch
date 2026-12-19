"""Regression tests for scheduling governance, anti-starvation, Pareto protection, batch-fill & launch confirmation."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import research_daemon as d
import research_planner as rp
import research_policy as policy
import research_state as rs


VALID_CHARTER_TEMPLATE = """---
research_mode: aggressive
mode_confirmed_by_user: true
development_domains: [dev_a]
confirmation_domains: [hold_b]
control_server: gpu-controller
project_dir: /mnt/nas/projects/test_proj
repo_dir: /mnt/nas/projects/test_proj/repo
dataset_nas_path: synthetic
dataset_key: synth
conda_env: base
run_cmd_template: 'python train.py --out-dir "$RGO_JOB_DIR"'
venue: ICML
primary_metric: val_bacc
direction: maximize
secondary_metrics:
  - macro_auroc
  - nll
eval_files:
  - eval.py
stage_a_min_gain: 0.005
max_gpus: {max_gpus}
max_hours: 6
max_waves: 10
github_repo: none
profile: research-max
reasoning_effort: ""
model: gpt-6.3-astra
service_tier: ""
{extra_frontmatter}
---

## 2. 论文定位与核心科学问题
现有 SOTA 在长尾与域外切片上校准失衡且存在过自信，我们提出理论可证伪的新对齐正则来修复该瓶颈。

## 4. Stage-A 与 Stage-B 口径
Stage-A 使用 20% 分层子集完整收敛（不截断 Epoch）；Stage-B 使用全量数据 + 3 seeds 报 mean ± std + 核心消融。

## 5. 可修改边界与绝对禁区
禁止修改 eval.py，禁止靠额外外部数据或换更大骨干刷点。
"""


def _make_base_project(tmp_dir, mode="aggressive"):
    br = rs.NASBridge(tmp_dir, force_local=True)
    paths = rs.ar_paths(br)
    Path(paths["reviews"]).mkdir(parents=True, exist_ok=True)
    Path(paths["literature"]).mkdir(parents=True, exist_ok=True)
    Path(paths["runtime"]).parent.mkdir(parents=True, exist_ok=True)
    Path(tmp_dir, "repo", "research").mkdir(parents=True, exist_ok=True)

    spec = {
        "schema_version": 3,
        "title": "Governance Test Project",
        "venue": "ICML",
        "domain": "CV / ML",
        "project_dir": tmp_dir,
        "repo_dir": tmp_dir + "/repo",
        "research_mode": mode,
        "development_domains": ["dev_a"] if mode == "aggressive" else [],
        "confirmation_domains": ["hold_b"] if mode == "aggressive" else [],
        "primary_metric": "val_bacc",
        "direction": "maximize",
        "secondary_metrics": ["macro_auroc", "nll"],
        "stage_a_min_gain": 0.005,
        "stage_a_max_primary_drop": 0.005,
        "eval_locks": {},
    }
    tree = {
        "schema_version": 2,
        "updated_at": rs.now_iso(),
        "nodes": {
            "baseline_stage_a": {
                "node_id": "baseline_stage_a",
                "parent_id": None,
                "title": "Baseline A",
                "tier": 1,
                "stage": "A",
                "is_baseline": True,
                "status": "keep",
                "metrics": {"val_bacc": 0.800, "macro_auroc": 0.850, "nll": 0.400},
                "slice_metrics": {"tail_bacc": 0.720, "ood_nll": 0.500},
                "fidelity_verified": True,
            }
        },
        "reviews": [],
    }
    br.write_json_atomic(paths["spec"], spec)
    br.write_json_atomic(paths["tree"], tree)
    br.write_json_atomic(paths["runtime"], {"wave": 1, "phase": "IDLE", "active_run_ids": []})
    return br, paths, spec, tree


class TestSchedulingGovernance(unittest.TestCase):
    def test_explore_gpu_reserve_resolution(self):
        self.assertEqual(policy.resolve_explore_gpu_reserve("auto", 1), 0)
        self.assertEqual(policy.resolve_explore_gpu_reserve("auto", 2), 1)
        self.assertEqual(policy.resolve_explore_gpu_reserve("auto", 3), 1)
        self.assertEqual(policy.resolve_explore_gpu_reserve("auto", 4), 2)
        self.assertEqual(policy.resolve_explore_gpu_reserve("auto", 10), 2)
        # Explicit integer clamped to cap - 1 so focus keeps >= 1 GPU
        self.assertEqual(policy.resolve_explore_gpu_reserve(12, 4), 3)
        self.assertEqual(policy.resolve_explore_gpu_reserve(0, 8), 0)
        self.assertEqual(policy.resolve_explore_gpu_reserve(5, 1), 0)

    def test_aging_starvation_and_new_family_cadence(self):
        spec = {"research_mode": "aggressive", "primary_metric": "val_bacc", "direction": "maximize"}
        tree = {
            "nodes": {
                "baseline_stage_a": {"is_baseline": True, "stage": "A", "status": "keep"},
                "n_res": {
                    "node_id": "n_res",
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "completed",
                    "critic_verdict": "INCUBATE",
                    "approved_wave": 5,
                    "registered_wave": 4,
                    "method_family": "fam_a",
                    "exploration_track": "new_mechanism",
                },
                "n_s1": {
                    "node_id": "n_s1",
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "pivoted",
                    "critic_verdict": "PIVOT",
                    "registered_wave": 6,
                    "method_family": "fam_a",
                    "exploration_track": "cross_branch",
                },
            },
            "reviews": [
                {"wave": 4, "node_id": "n_res", "verdict": "DIAGNOSE"},
                {"wave": 5, "node_id": "n_res", "verdict": "INCUBATE"},
                {"wave": 6, "node_id": "n_s1", "verdict": "PIVOT"},
                {"wave": 7, "node_id": "n_res", "verdict": "EXPLORE"},
                {"wave": 8, "node_id": "n_s1", "verdict": "PIVOT"},
            ],
        }
        # Sparse wave (wave 6): n_res approved at 5 -> wait 1 < 2 -> NOT starved yet
        s6 = policy.analyze_scheduling_state(tree, spec, wave=6, max_gpus=10)
        self.assertEqual(s6["starved_p0"], [])
        self.assertFalse(s6["new_family_due"])

        # Wave 7: 7 - 5 = 2 >= max_wait_waves(2) -> n_res becomes starved_p0
        s7 = policy.analyze_scheduling_state(tree, spec, wave=7, max_gpus=10)
        self.assertEqual(s7["starved_p0"], ["n_res"])
        self.assertEqual(s7["explore_gpu_reserve_effective"], 2)
        self.assertEqual(s7["focus_gpu_budget"], 8)
        self.assertEqual(s7["target_parallel_jobs"], 10)

        # Wave 9: 4 activity waves (5,6,7,8) since last new_mechanism wave 4 -> new_family_due=True
        s9 = policy.analyze_scheduling_state(tree, spec, wave=9, max_gpus=10)
        self.assertTrue(s9["new_family_due"])
        self.assertEqual(s9["waves_since_new_family"], 4)

        # Once a follow-up child is registered after wave 5, starvation clears
        tree["nodes"]["n_res_child"] = {
            "node_id": "n_res_child",
            "parent_id": "n_res",
            "incubation_root": "n_res",
            "stage": "A",
            "status": "pending",
            "registered_wave": 9,
        }
        s9_after = policy.analyze_scheduling_state(tree, spec, wave=9, max_gpus=10)
        self.assertEqual(s9_after["starved_p0"], [])

    def test_pareto_protection_wip_cap_and_pareto_reserve_eviction(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(io.StringIO()), patch.object(rs, "render_all_docs"):
            br, paths, spec, tree = _make_base_project(tmp, mode="aggressive")

            def run(*args):
                ns = rs.build_parser().parse_args(
                    [args[0], "--project-dir", tmp, "--local"] + list(args[1:])
                )
                return ns.func(ns)

            # Node with slight primary drop (-0.004) BUT clear macro_auroc (+0.025) & tail_bacc (+0.04)
            tree["nodes"]["cand_pareto"] = {
                "node_id": "cand_pareto",
                "parent_id": "baseline_stage_a",
                "title": "Pareto Node",
                "tier": 1,
                "stage": "A",
                "is_baseline": False,
                "status": "completed",
                "fidelity_verified": True,
                "metrics": {"val_bacc": 0.796, "macro_auroc": 0.875, "nll": 0.370},
                "slice_metrics": {"tail_bacc": 0.760},
            }
            # Catastrophic collapse node (val_bacc 0.40) -> should be KILLable normally
            tree["nodes"]["cand_collapse"] = {
                "node_id": "cand_collapse",
                "parent_id": "baseline_stage_a",
                "title": "Collapse Node",
                "tier": 1,
                "stage": "A",
                "is_baseline": False,
                "status": "completed",
                "fidelity_verified": True,
                "metrics": {"val_bacc": 0.400, "macro_auroc": 0.880},
                "slice_metrics": {},
            }
            # 3 active INCUBATE lineages to fill M=3, plus a 4th candidate
            for i in range(4):
                tree["nodes"]["f" + str(i)] = {
                    "node_id": "f" + str(i),
                    "parent_id": "baseline_stage_a",
                    "title": "Focus " + str(i),
                    "tier": 1,
                    "stage": "A",
                    "is_baseline": False,
                    "status": "completed",
                    "fidelity_verified": True,
                    "metrics": {"val_bacc": 0.810 + 0.001 * i, "macro_auroc": 0.850 + (0.04 if i == 3 else 0.0)},
                    "slice_metrics": {},
                }
            br.write_json_atomic(paths["tree"], tree)

            # 1. Pareto Protection blocks KILL on cand_pareto, allows override with reason, allows KILL on collapse
            self.assertEqual(
                run(
                    "record-review", "--wave", "2", "--node-id", "cand_pareto",
                    "--verdict", "KILL", "--fidelity-verified", "--rationale", "drop", "--directive", "stop"
                ),
                2,
            )
            self.assertEqual(
                run(
                    "record-review", "--wave", "2", "--node-id", "cand_collapse",
                    "--verdict", "KILL", "--fidelity-verified", "--rationale", "collapse", "--directive", "stop"
                ),
                0,
            )
            self.assertEqual(
                run(
                    "record-review", "--wave", "2", "--node-id", "cand_pareto",
                    "--verdict", "KILL", "--fidelity-verified",
                    "--pareto-override-reason", "confirmed label leakage",
                    "--rationale", "leak", "--directive", "stop"
                ),
                0,
            )

            # 2. WIP Cap M=3 allows f0, f1, f2 as INCUBATE, blocks f3, allows PARK for f3
            for i in range(3):
                self.assertEqual(
                    run(
                        "record-review", "--wave", "3", "--node-id", "f" + str(i),
                        "--verdict", "INCUBATE", "--fidelity-verified", "--rationale", "ok", "--directive", "[IMPL:core] dig"
                    ),
                    0,
                )
            t_after = br.read_json(paths["tree"])
            self.assertEqual(t_after["nodes"]["f0"]["approved_wave"], 3)

            self.assertEqual(
                run(
                    "record-review", "--wave", "3", "--node-id", "f3",
                    "--verdict", "INCUBATE", "--fidelity-verified", "--rationale", "4th", "--directive", "[IMPL:core] dig"
                ),
                2,
            )
            # Overflow f3 can be PARKed cleanly into Reserve Pool
            self.assertEqual(
                run(
                    "record-review", "--wave", "3", "--node-id", "f3",
                    "--verdict", "PARK", "--fidelity-verified",
                    "--park-reason", "positive_mean_trend", "--reopen-trigger", "WIP slot opens",
                    "--rationale", "wip full", "--directive", "wait for slot"
                ),
                0,
            )

            # 3. Reserve Pool default cap=8 and Pareto-aware eviction (strictly dominated node evicted first)
            t2 = br.read_json(paths["tree"])
            # f3 is parked; add 7 frontier-leading parked nodes + 1 strictly dominated high-priority parked node
            t2["nodes"]["dom_park"] = {
                "node_id": "dom_park",
                "parent_id": "baseline_stage_a",
                "stage": "A",
                "status": "parked",
                "park_priority": 4.9,
                "metrics": {"val_bacc": 0.780, "macro_auroc": 0.840, "nll": 0.450},
                "slice_metrics": {},
                "updated_at": "2026-12-18T12:00:00",
            }
            for k in range(7):
                t2["nodes"]["p_good_" + str(k)] = {
                    "node_id": "p_good_" + str(k),
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "parked",
                    "park_priority": 3.0 + 0.05 * k,
                    "metrics": {"val_bacc": 0.820 - 0.001 * k, "macro_auroc": 0.860 + 0.002 * k, "nll": 0.350},
                    "slice_metrics": {},
                    "updated_at": "2026-12-18T11:00:00",
                }
            # 9 parked nodes -> default cap 8 must evict strictly dominated 'dom_park' first!
            evicted = rs.enforce_reserve_capacity(t2, capacity=rs.DEFAULT_RESERVE_CAPACITY, spec=spec)
            self.assertEqual(rs.DEFAULT_RESERVE_CAPACITY, 8)
            self.assertEqual(evicted, ["dom_park"])

    def test_planner_starvation_escalation_and_batch_cards(self):
        spec = {
            "research_mode": "aggressive",
            "development_domains": ["dev_a"],
            "primary_metric": "val_bacc",
            "direction": "maximize",
        }
        tree = {
            "nodes": {
                "baseline_stage_a": {"is_baseline": True, "stage": "A", "status": "keep"},
                "cand_p0": {
                    "node_id": "cand_p0",
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "completed",
                    "critic_verdict": "INCUBATE",
                    "approved_wave": 5,
                    "registered_wave": 4,
                    "method_family": "fam_a",
                    "exploration_track": "new_mechanism",
                },
            },
            "reviews": [{"wave": 5, "node_id": "cand_p0", "verdict": "INCUBATE", "directive": "[IMPL:core] test"}],
        }
        cards = [
            {
                "id": "card" + str(i),
                "family": "fam_" + str(i),
                "hypothesis": "hyp " + str(i),
                "basis": "b",
                "design": "d",
                "expected": "e",
                "falsifier": "f",
                "when": "ready",
                "fallback": "fb",
                "stage": "A",
                "track": "new_mechanism",
                "parent": "baseline_stage_a",
                "gpus": 1,
                "config": {"i": i},
                "state": "candidate",
            }
            for i in range(4)
        ]
        # Wave 7: cand_p0 waited 2 waves and none of `cards` targets parent='cand_p0' -> L2 starved_p0
        r = rp.decision(tree, spec, 7, {"last_deep": 6}, cards, cap=10)
        self.assertEqual(r["level"], 2)
        self.assertIn("starved_p0", r["reasons"])

        # Once a card targets parent='cand_p0', route stays L0 (ready to dispatch immediately) and brief exposes batch_cards
        cards[0]["parent"] = "cand_p0"
        cards[0]["track"] = "incubation"
        r2 = rp.decision(tree, spec, 7, {"last_deep": 6}, cards, cap=10)
        self.assertEqual(r2["level"], 0)
        brief_text = rp.brief(
            {
                "budget": {"max_gpus": 10},
                "memory": rp.memory(tree, 7, cards),
                "project": {},
                "route": r2,
                "queue": cards,
                "old": {},
            },
            critic=False,
        )
        payload = json.loads(brief_text.splitlines()[-1])
        self.assertEqual(len(payload["batch_cards"]), 4)
        self.assertEqual(payload["scheduling"]["explore_gpu_reserve_effective"], 2)

    def test_mission_validation_and_launch_config_table(self):
        good = VALID_CHARTER_TEMPLATE.format(max_gpus=10, extra_frontmatter="")
        res_ok = rs.validate_mission_text(good, offline=True)
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertIn("launch_config_table", res_ok)
        rep = rs.format_mission_report(res_ok)
        self.assertIn("启动参数确认表", rep)
        self.assertIn("aggressive", rep)
        self.assertIn("10", rep)
        self.assertIn("在研攻坚谱系上限 (M)", rep)

        bad_res = rs.validate_mission_text(
            VALID_CHARTER_TEMPLATE.format(max_gpus=2, extra_frontmatter="explore_gpu_reserve: 2"),
            offline=True,
        )
        self.assertFalse(bad_res["ok"])
        self.assertTrue(any("explore_gpu_reserve" in r["field"] for r in bad_res["red"]))

        bad_focus = rs.validate_mission_text(
            VALID_CHARTER_TEMPLATE.format(max_gpus=4, extra_frontmatter="max_active_focus: 0"),
            offline=True,
        )
        self.assertFalse(bad_focus["ok"])
        self.assertTrue(any("max_active_focus" in r["field"] for r in bad_focus["red"]))

    def test_legacy_spec_without_scheduling_key_and_daemon_dry_run_banner(self):
        with tempfile.TemporaryDirectory() as tmp:
            br, paths, spec, tree = _make_base_project(tmp, mode="conservative")
            # Legacy spec has no "scheduling" key at all
            self.assertNotIn("scheduling", spec)
            cfg = policy.resolve_scheduling_config(spec)
            self.assertEqual(cfg["max_active_focus"], 3)
            self.assertEqual(cfg["reserve_capacity"], 8)

            # Daemon dry-run prints Startup Parameter Confirmation Table
            br.write_text_atomic(paths["mission"], VALID_CHARTER_TEMPLATE.format(max_gpus=4, extra_frontmatter=""))
            spec["research_mode"] = "aggressive"
            spec["development_domains"] = ["dev_a"]
            spec["confirmation_domains"] = ["hold_b"]
            spec["mode_history"] = [{"mode": "aggressive"}]
            br.write_json_atomic(paths["spec"], spec)
            out = io.StringIO()
            argv = [
                "research_daemon.py", "--project-dir", tmp, "--local", "--codex-mode", "local",
                "--max-gpus", "4", "--max-waves", "1", "--profile", "research-max",
                "--research-mode", "aggressive", "--github-repo", "none", "--dry-run", "--no-email-notify",
            ]
            with contextlib.ExitStack() as st:
                st.enter_context(patch.object(sys, "argv", argv))
                st.enter_context(contextlib.redirect_stdout(out))
                st.enter_context(patch.object(d, "validate_mission_text", return_value={"ok": True, "yellow": []}))
                rc = d.main()
            self.assertEqual(rc, 0)
            stdout_txt = out.getvalue()
            self.assertIn("启动参数确认表", stdout_txt)
            self.assertIn("在研攻坚谱系上限 (M)", stdout_txt)
            self.assertIn("explore_gpu_reserve", stdout_txt)
            self.assertIn("小切片噪声大", stdout_txt)

    def test_nan_inf_bool_safety_in_pareto_and_dominance(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(io.StringIO()), patch.object(rs, "render_all_docs"):
            br, paths, spec, tree = _make_base_project(tmp, mode="aggressive")

            # NaN primary metric MUST be catastrophic=True, protected=False, and KILLable
            tree["nodes"]["n_nan"] = {
                "node_id": "n_nan",
                "parent_id": "baseline_stage_a",
                "title": "NaN Node",
                "tier": 1,
                "stage": "A",
                "is_baseline": False,
                "status": "completed",
                "fidelity_verified": True,
                "metrics": {"val_bacc": float("nan"), "macro_auroc": 0.99},
                "slice_metrics": {"tail_bacc": 0.95},
            }
            # +inf secondary / bool slice MUST NOT trigger Pareto protection
            tree["nodes"]["n_inf_bool"] = {
                "node_id": "n_inf_bool",
                "parent_id": "baseline_stage_a",
                "title": "Inf/Bool Node",
                "tier": 1,
                "stage": "A",
                "is_baseline": False,
                "status": "completed",
                "fidelity_verified": True,
                "metrics": {"val_bacc": 0.799, "macro_auroc": float("inf")},
                "slice_metrics": {"tail_bacc": True},
            }
            br.write_json_atomic(paths["tree"], tree)

            pp_nan = rs.evaluate_pareto_protection(spec, tree, tree["nodes"]["n_nan"])
            self.assertFalse(pp_nan["protected"])
            self.assertTrue(pp_nan["catastrophic"])

            pp_inf = rs.evaluate_pareto_protection(spec, tree, tree["nodes"]["n_inf_bool"])
            self.assertFalse(pp_inf["protected"])

            # Both should be KILLable without --pareto-override-reason
            for nid in ("n_nan", "n_inf_bool"):
                ns = rs.build_parser().parse_args([
                    "record-review", "--project-dir", tmp, "--local",
                    "--wave", "2", "--node-id", nid, "--verdict", "KILL",
                    "--fidelity-verified", "--rationale", "invalid/nonfinite", "--directive", "stop"
                ])
                self.assertEqual(ns.func(ns), 0)

            # _is_strictly_dominated safely ignores NaN/Inf/bool values
            self.assertFalse(
                rs._is_strictly_dominated(
                    tree["nodes"]["n_inf_bool"],
                    [tree["nodes"]["n_nan"]],
                    spec,
                )
            )

    def test_legacy_wip_transition_summary_and_builder_packing_prompts(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(io.StringIO()), patch.object(rs, "render_all_docs"):
            br, paths, spec, tree = _make_base_project(tmp, mode="aggressive")
            # Legacy 6 active INCUBATE lineages (> M=3) + 1 unreviewed Pareto candidate + 1 new candidate
            for i in range(6):
                tree["nodes"]["leg_" + str(i)] = {
                    "node_id": "leg_" + str(i),
                    "parent_id": "baseline_stage_a",
                    "title": "Legacy " + str(i),
                    "tier": 1,
                    "stage": "A",
                    "is_baseline": False,
                    "status": "completed",
                    "fidelity_verified": True,
                    "critic_verdict": "INCUBATE",
                    "approved_wave": 5,
                    "metrics": {"val_bacc": 0.81 + 0.001 * i},
                    "slice_metrics": {},
                }
            tree["nodes"]["unrev_pareto"] = {
                "node_id": "unrev_pareto",
                "parent_id": "baseline_stage_a",
                "title": "Unreviewed Pareto",
                "tier": 1,
                "stage": "A",
                "is_baseline": False,
                "status": "completed",
                "fidelity_verified": True,
                "metrics": {"val_bacc": 0.799, "macro_auroc": 0.89},
                "slice_metrics": {"tail_bacc": 0.78},
            }
            br.write_json_atomic(paths["tree"], tree)

            s = policy.analyze_scheduling_state(tree, spec, wave=8, max_gpus=10)
            self.assertTrue(s["wip_overflow_transition"])
            self.assertEqual(s["wip_excess"], 3)

            # Summary with max_gpus=10 renders WIP transition banner & Pareto noise hint
            summary_txt = rs.format_summary_text(br, spec, tree, runtime={"wave": 7}, max_gpus=10)
            self.assertIn("WIP 过渡期 / WIP_TRANSITION", summary_txt)
            self.assertIn("超额 `3` 条", summary_txt)
            self.assertIn("小切片随机噪声", summary_txt)

            # 7th new INCUBATE is blocked during transition, while existing leg_0 can be PARKed cleanly
            ns_block = rs.build_parser().parse_args([
                "record-review", "--project-dir", tmp, "--local", "--wave", "8",
                "--node-id", "unrev_pareto", "--verdict", "INCUBATE",
                "--fidelity-verified", "--rationale", "try 7th", "--directive", "[IMPL:core] x"
            ])
            self.assertEqual(ns_block.func(ns_block), 2)

            # Existing legacy lineages can be transitioned (e.g. leg_0..3 PARKed -> excess drains to 0)
            for idx in range(4):
                ns_park = rs.build_parser().parse_args([
                    "record-review", "--project-dir", tmp, "--local", "--wave", "8",
                    "--node-id", "leg_" + str(idx), "--verdict", "PARK", "--fidelity-verified",
                    "--park-reason", "positive_mean_trend", "--reopen-trigger", "drain",
                    "--rationale", "drain transition", "--directive", "wait"
                ])
                self.assertEqual(ns_park.func(ns_park), 0)

            tree_after = br.read_json(paths["tree"])
            s_after = policy.analyze_scheduling_state(tree_after, spec, wave=9, max_gpus=10)
            self.assertFalse(s_after["wip_overflow_transition"])
            self.assertEqual(s_after["wip_excess"], 0)
            self.assertFalse(s_after["focus_full"])

            # Verify Builder prompt contains atomic jobs.json packing & P0 anti-starvation override
            rt_paths = {
                "skill_dir": "/skill",
                "state_script": "/skill/scripts/research_state.py",
                "state_flags": "--project-dir " + tmp,
                "rgo_script": "/rgo.py",
                "rgo_flags": "",
                "lit_script": "/skill/scripts/lit_search.py",
                "edit_guidance": "Edit NAS only.",
            }
            bp = d.build_builder_prompt(rt_paths, tmp, tmp + "/repo", wave=9, max_gpus=10)
            self.assertIn("jobs.json", bp)
            self.assertIn("len(manifests) == 1", bp)
            self.assertIn("starvation is strictly worse than straggler wait", bp)
            self.assertIn("wip_overflow_transition", bp)


if __name__ == "__main__":
    unittest.main()
