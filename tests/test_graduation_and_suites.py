import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SKILL_SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")
if SKILL_SCRIPTS not in sys.path:
    sys.path.insert(0, SKILL_SCRIPTS)

import research_policy as policy  # noqa: E402
import research_planner as rp  # noqa: E402
import research_state as rs  # noqa: E402
import reasoning_profiles as rprof  # noqa: E402
from nas_bridge import NASBridge  # noqa: E402


CHARTER_BASE = """---
research_mode: aggressive
mode_confirmed_by_user: true
development_domains: [dev_a, dev_b]
confirmation_domains: {confirm}
control_server: gpu-ctrl
project_dir: /mnt/nas/projects/test_grad
repo_dir: /mnt/nas/projects/test_grad/repo
dataset_nas_path: /mnt/nas/datasets/src
dataset_key: test-src
conda_env: system
run_cmd_template: 'bash run.sh experiment.py'
venue: ICML
primary_metric: source_oof_macro_bacc
direction: maximize
secondary_metrics:
  - macro_auroc
  - nll
eval_files:
  - eval.py
stage_a_min_gain: 0.002
max_gpus: 4
max_hours: 4
max_waves: null
github_repo: none
profile: research-max
reasoning_effort: ""
model: gpt-6.3-astra
{extra}
---
# 测试课题
## 1. NAS 路径与运行环境
测试项目，使用 NAS 路径。
## 2. 论文定位与核心科学问题
ICML 2027。现有多检测器融合在跨域分布偏移下容易受单一强偏差检测器主导，需要可证伪的稳健聚合机制。
## 3. 评测契约与防作弊红线
主指标 source_oof_macro_bacc maximize，锁定 eval.py。
## 4. Stage-A 与 Stage-B 口径
Stage-A 缩小问题宽度验证，完整收敛。
Stage-B 包括 3 seeds 消融与论文验收表验证。
## 5. 可修改边界与绝对禁区
{boundary}
## 6. 已有进展与避坑记录
已尝试简单平均，泛化退化明显，失败。
"""


def _make_project(tmp, mode="aggressive"):
    ar = Path(tmp) / ".autoresearch"
    (ar / "runtime").mkdir(parents=True, exist_ok=True)
    (ar / "reviews").mkdir(parents=True, exist_ok=True)
    repo = Path(tmp) / "repo"
    (repo / "research").mkdir(parents=True, exist_ok=True)
    eval_file = repo / "eval.py"
    eval_file.write_text("print('ok')\n", encoding="utf-8")
    br = NASBridge(tmp, force_local=True)
    paths = rs.ar_paths(br)
    spec = {
        "schema_version": 3,
        "title": "Test Grad",
        "venue": "ICML",
        "domain": "CV",
        "project_dir": tmp,
        "repo_dir": str(repo),
        "research_mode": mode,
        "development_domains": ["dev_a", "dev_b"] if mode == "aggressive" else [],
        "confirmation_domains": ["blind_c"] if mode == "aggressive" else [],
        "used_development_domains": ["dev_a", "dev_b"] if mode == "aggressive" else [],
        "primary_metric": "source_oof_macro_bacc",
        "direction": "maximize",
        "secondary_metrics": ["macro_auroc", "nll"],
        "stage_a_min_gain": 0.002,
        "stage_a_max_primary_drop": 0.005,
        "eval_locks": {"eval.py": br.sha256_file(str(eval_file))},
        "stage_b_suites": ["table1 | in-repo | Main table"],
        "stage_c_blind_suites": ["blind_c | in-repo | Blind table"] if mode == "aggressive" else [],
    }
    tree = {
        "schema_version": 2,
        "nodes": {
            "baseline_stage_a": {
                "node_id": "baseline_stage_a",
                "parent_id": None,
                "stage": "A",
                "is_baseline": True,
                "status": "keep",
                "fidelity_verified": True,
                "metrics": {"source_oof_macro_bacc": 0.887, "macro_auroc": 0.957, "nll": 0.333},
                "slice_metrics": {},
            }
        },
        "reviews": [],
    }
    br.write_json_atomic(paths["spec"], spec)
    br.write_json_atomic(paths["tree"], tree)
    br.write_json_atomic(paths["runtime"], rs.normalize_runtime({"wave": 10, "phase": "IDLE"}))
    return br, paths, spec, tree


class GraduationAndSuitesTests(unittest.TestCase):
    def test_stage_e_pareto_dominance_protects_ood_champions_from_reserve_eviction(self):
        spec = {
            "research_mode": "aggressive",
            "primary_metric": "source_oof_macro_bacc",
            "direction": "maximize",
            "secondary_metrics": ["macro_auroc", "nll"],
            "stage_a_min_gain": 0.002,
            "stage_a_max_primary_drop": 0.005,
            "development_domains": ["dev_a", "dev_b"],
        }
        tree = {
            "nodes": {
                "baseline_stage_a": {
                    "node_id": "baseline_stage_a",
                    "stage": "A",
                    "is_baseline": True,
                    "status": "keep",
                    "metrics": {"source_oof_macro_bacc": 0.887, "macro_auroc": 0.957, "nll": 0.333},
                },
                # Source-overfitting peer: beats cand_b on every Stage-A metric, but BAD on Stage-E!
                "src_overfit": {
                    "node_id": "src_overfit",
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "completed",
                    "fidelity_verified": True,
                    "metrics": {"source_oof_macro_bacc": 0.975, "macro_auroc": 0.997, "nll": 0.120},
                    "stage_e": {
                        "gains": {"macro_bacc": -0.012, "macro_auroc": 0.039, "worst_domain": -0.004},
                        "signals": ["macro_auroc"],
                    },
                },
                # OOD champion (like cand_b): slightly lower source metric, dominates Stage-E BAcc & worst_domain
                "cand_b": {
                    "node_id": "cand_b",
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "parked",
                    "park_priority": 1.0,
                    "fidelity_verified": True,
                    "incubation_root": "root_2",
                    "metrics": {"source_oof_macro_bacc": 0.968, "macro_auroc": 0.995, "nll": 0.135},
                    "stage_e": {
                        "gains": {"macro_bacc": 0.0040, "macro_auroc": 0.0387, "worst_domain": 0.0135},
                        "signals": ["macro_bacc", "single_source", "macro_auroc", "worst_domain"],
                    },
                    "updated_at": "2026-12-19T01:00:00",
                },
                # Source-only peer without Stage-E must NOT dominate cand_b either
                "no_se_peer": {
                    "node_id": "no_se_peer",
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "completed",
                    "metrics": {"source_oof_macro_bacc": 0.990, "macro_auroc": 0.999, "nll": 0.050},
                },
            },
            "reviews": [],
        }
        # Strictly dominated check must return False for cand_b
        self.assertFalse(
            rs._is_strictly_dominated(tree["nodes"]["cand_b"], list(tree["nodes"].values()), spec)
        )
        # Add 3 incubation children so cand_b is mature + graduation_ready, plus 8 dominated parked nodes
        for i in range(3):
            tree["nodes"]["root_2_child_" + str(i)] = {
                "node_id": "root_2_child_" + str(i),
                "stage": "A",
                "status": "completed",
                "incubation_root": "root_2",
            }
        for i in range(8):
            tree["nodes"]["dom_" + str(i)] = {
                "node_id": "dom_" + str(i),
                "parent_id": "baseline_stage_a",
                "stage": "A",
                "status": "parked",
                "park_priority": 4.0,
                "metrics": {"source_oof_macro_bacc": 0.880, "macro_auroc": 0.900, "nll": 0.500},
                "stage_e": {
                    "gains": {"macro_bacc": -0.020, "macro_auroc": 0.010, "worst_domain": -0.010},
                    "signals": ["macro_auroc"],
                },
                "updated_at": "2026-12-19T02:00:00",
            }
        evicted = rs.enforce_reserve_capacity(tree, capacity=8, spec=spec)
        self.assertEqual(len(evicted), 1)
        self.assertNotIn("cand_b", evicted)
        self.assertTrue(evicted[0].startswith("dom_"))

    def test_evaluate_graduation_candidates_filters_and_caps_lineages(self):
        spec = {
            "research_mode": "aggressive",
            "primary_metric": "source_oof_macro_bacc",
            "direction": "maximize",
            "development_domains": ["dev_a", "dev_b"],
            "stage_a_min_gain": 0.002,
            "stage_a_max_primary_drop": 0.005,
        }
        nodes = {
            "baseline_stage_a": {
                "node_id": "baseline_stage_a",
                "stage": "A",
                "is_baseline": True,
                "status": "keep",
                "metrics": {"source_oof_macro_bacc": 0.887},
            }
        }

        def add_lineage(root, reps, trials=3):
            for idx, (nid, d_bacc, d_auc, d_worst, sigs, src_v, extra) in enumerate(reps):
                n = {
                    "node_id": nid,
                    "parent_id": "baseline_stage_a" if idx == 0 else root,
                    "incubation_root": root if idx > 0 else "",
                    "stage": "A",
                    "status": "completed",
                    "fidelity_verified": True,
                    "critic_verdict": "INCUBATE",
                    "metrics": {"source_oof_macro_bacc": src_v},
                    "stage_e": {
                        "gains": {"macro_bacc": d_bacc, "macro_auroc": d_auc, "worst_domain": d_worst},
                        "signals": sigs,
                    },
                }
                n.update(extra or {})
                nodes[nid] = n
            existing = sum(1 for x in nodes.values() if x.get("incubation_root") == root)
            for k in range(max(0, trials - existing)):
                cid = "{}_t{}".format(root, k)
                nodes[cid] = {"node_id": cid, "stage": "A", "status": "pivoted", "incubation_root": root}

        # 4 qualifying lineages (including cand_d with -0.07% source delta)
        add_lineage("r1", [("root_1", 0.0038, 0.0336, 0.0138, ["macro_bacc", "single_source", "macro_auroc", "worst_domain"], 0.960, {}),
                           ("cand_a", 0.0041, 0.0337, 0.0138, ["macro_bacc", "single_source", "macro_auroc", "worst_domain"], 0.961, {})])
        add_lineage("r2", [("root_2", 0.0039, 0.0382, 0.0135, ["macro_bacc", "single_source", "macro_auroc", "worst_domain"], 0.968, {}),
                           ("cand_b", 0.0040, 0.0387, 0.0135, ["macro_bacc", "single_source", "macro_auroc", "worst_domain"], 0.968, {"status": "parked"})])
        add_lineage("r3", [("root_3", 0.0032, 0.0380, 0.0140, ["macro_bacc", "single_source", "macro_auroc", "worst_domain"], 0.969, {}),
                           ("cand_c", 0.0033, 0.0384, 0.0142, ["macro_bacc", "single_source", "macro_auroc", "worst_domain"], 0.969, {})])
        add_lineage("r4", [("cand_d", 0.0029, 0.0079, 0.0199, ["macro_auroc", "worst_domain"], 0.8863, {"incubation_root": "root_4"})], trials=1)
        # 5th qualifying lineage -> capped by max_stage_b_candidates=4
        add_lineage("r5", [("weak_5th", 0.0010, 0.0080, 0.0050, ["macro_auroc", "worst_domain"], 0.900, {})])
        # Single-signal node -> excluded
        add_lineage("rsig", [("single_sig", 0.0001, 0.0500, 0.0010, ["macro_auroc"], 0.950, {})])
        # Negative macro_bacc node -> excluded
        add_lineage("rneg", [("neg_bacc", -0.0020, 0.0400, 0.0120, ["macro_auroc", "worst_domain"], 0.960, {})])
        # Explicitly rejected -> excluded
        add_lineage("rrej", [("rej_node", 0.0050, 0.0500, 0.0200, ["macro_bacc", "macro_auroc", "worst_domain"], 0.970, {"graduation_rejected_reason": "spurious"})])

        # Fix cand_d maturity (trials_used=1, on Pareto frontier -> mature)
        nodes["root_4_t0"] = {"node_id": "root_4_t0", "stage": "A", "status": "completed", "incubation_root": "root_4"}

        res = policy.evaluate_graduation_candidates({"nodes": nodes, "reviews": []}, spec, 12)
        self.assertEqual(res["graduation_ready_ids"], ["cand_a", "cand_b", "cand_c", "cand_d"])
        self.assertEqual(res["stage_b_slots_remaining"], 4)
        self.assertEqual(res["max_stage_b_candidates"], 4)

    def test_graduation_deepen_restores_parked_status_bypasses_wip_and_passes_stage_b_gate(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            br, paths, spec, tree = _make_project(tmp, mode="aggressive")
            # Fill WIP cap M=3 with 3 unrelated active INCUBATE lineages
            for i in range(3):
                rid = "focus_" + str(i)
                tree["nodes"][rid] = {
                    "node_id": rid,
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "completed",
                    "critic_verdict": "INCUBATE",
                    "approved_wave": 10,
                    "fidelity_verified": True,
                    "metrics": {"source_oof_macro_bacc": 0.910},
                }
            # Parked OOD winner with slight source drop (-0.0007)
            tree["nodes"]["cand_d"] = {
                "node_id": "cand_d",
                "parent_id": "baseline_stage_a",
                "stage": "A",
                "status": "parked",
                "tier": 1,
                "fidelity_verified": True,
                "approved_wave": 5,
                "registered_wave": 5,
                "critic_verdict": "PARK",
                "metrics": {"source_oof_macro_bacc": 0.8863, "macro_auroc": 0.958},
                "stage_e": {
                    "gains": {"macro_bacc": 0.0029, "macro_auroc": 0.0079, "worst_domain": 0.0199},
                    "signals": ["macro_auroc", "worst_domain"],
                },
            }
            br.write_json_atomic(paths["tree"], tree)

            # Record DEEPEN --approve-stage-b even though WIP=3/3 is full and status was parked!
            argv = [
                "record-review", "--project-dir", tmp, "--local",
                "--wave", "11", "--node-id", "cand_d", "--verdict", "DEEPEN",
                "--approve-stage-b", "--fidelity-verified",
                "--rationale", "达到毕业门禁，放行 Stage-B 论文表",
                "--directive", "[IMPL:core] 执行 stage_b_suites",
            ]
            args = rs.build_parser().parse_args(argv)
            rc = args.func(args)
            self.assertEqual(rc, 0)

            updated_tree = br.read_json(paths["tree"])
            self.assertEqual(updated_tree["nodes"]["cand_d"]["status"], "completed")
            self.assertTrue(updated_tree["nodes"]["cand_d"]["approve_stage_b"])

            passed, report = rs.check_stage_b_gate(br, spec, updated_tree, "cand_d")
            self.assertTrue(passed, report)
            self.assertEqual(report["evidence_mode"], "stage_e_graduation_evidence")

    def test_validate_mission_suites_conflicts_contradictions_yellow_and_service_tier_default(self):
        # 1. Clean PASS with 0 red, 0 yellow, and default service_tier == ""
        clean_md = CHARTER_BASE.format(
            confirm="[blind_a, blind_b]",
            extra=(
                'stage_b_suites:\n'
                '  - "table1 | /mnt/nas/datasets/src | Main table"\n'
                '  - "table2 | /mnt/nas/other_proj | Cross benchmark"\n'
                'stage_c_blind_suites:\n'
                '  - "blind_a | /mnt/nas/other_blind | One-shot blind"\n'
                'graduation_min_signals: 2\n'
                'service_tier: ""'
            ),
            boundary="除任务书 stage_b_suites / stage_c_blind_suites 明确授权的只读路径外，禁止读取其他项目或回喂调参。",
        )
        res_clean = rs.validate_mission_text(clean_md, offline=True)
        self.assertTrue(res_clean["ok"], res_clean)
        self.assertEqual(res_clean["yellow_count"], 0, res_clean["yellow"])
        self.assertEqual(res_clean["parsed"]["service_tier"], "")
        self.assertIn("stage_b_suites", res_clean["launch_config_table"])
        self.assertIn("stage_c_blind_suites", res_clean["launch_config_table"])
        self.assertIn("毕业晋升门禁", res_clean["launch_config_table"])

        # Missing service_tier in frontmatter defaults to "" (standard), NOT "priority"
        no_svc_md = clean_md.replace('service_tier: ""\n', "")
        self.assertEqual(rs.validate_mission_text(no_svc_md, offline=True)["parsed"]["service_tier"], "")

        # 2. Red blocker: overlap between stage_c_blind_suites and development_domains
        overlap_md = CHARTER_BASE.format(
            confirm="[blind_a]",
            extra=(
                'stage_b_suites:\n'
                '  - "blind_a | /mnt/nas/x | bad"\n'
                'stage_c_blind_suites:\n'
                '  - "dev_a | /mnt/nas/y | bad"\n'
                'graduation_min_signals: 2'
            ),
            boundary="除 stage_b_suites / stage_c_blind_suites 授权只读路径外，禁止读取其他项目。",
        )
        res_ov = rs.validate_mission_text(overlap_md, offline=True)
        self.assertFalse(res_ov["ok"])
        red_fields = {r["field"] for r in res_ov["red"]}
        self.assertIn("stage_b_suites", red_fields)
        self.assertIn("stage_c_blind_suites", red_fields)

        # 3. Red blocker: blanket ban contradicts external suite path
        ban_md = CHARTER_BASE.format(
            confirm="[blind_a]",
            extra=(
                'stage_b_suites:\n'
                '  - "table2 | /mnt/nas/other_proj | Cross benchmark"\n'
                'graduation_min_signals: 2'
            ),
            boundary="禁止读取其他项目，禁止使用未授权新数据。",
        )
        res_ban = rs.validate_mission_text(ban_md, offline=True)
        self.assertFalse(res_ban["ok"])
        self.assertTrue(any(r["field"] == "consistency.suite_boundary" for r in res_ban["red"]))

        # 4. Yellow warnings when suites omitted in aggressive mode
        bare_md = CHARTER_BASE.format(
            confirm="[]",
            extra="",
            boundary="禁止修改评测文件与划分。",
        )
        res_bare = rs.validate_mission_text(bare_md, offline=True)
        self.assertTrue(res_bare["ok"], res_bare)
        y_fields = {y["field"] for y in res_bare["yellow"]}
        self.assertIn("stage_b_suites", y_fields)
        self.assertIn("stage_c_blind_suites", y_fields)

    def test_planner_stage_b_cards_and_critic_stage_graduation_routing(self):
        spec = {
            "research_mode": "aggressive",
            "development_domains": ["dev_a"],
            "primary_metric": "source_oof_macro_bacc",
            "direction": "maximize",
        }
        tree = {
            "nodes": {
                "baseline_stage_a": {"node_id": "baseline_stage_a", "stage": "A", "is_baseline": True, "status": "keep"},
                "cand_a": {
                    "node_id": "cand_a",
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "completed",
                    "critic_verdict": "DEEPEN",
                    "approve_stage_b": True,
                    "fidelity_verified": True,
                    "metrics": {"source_oof_macro_bacc": 0.96},
                },
            },
            "reviews": [{"wave": 11, "node_id": "cand_a", "verdict": "DEEPEN", "directive": "[IMPL:core] run stage B"}],
        }
        # Critic routing must return full "critic" (not "critic_light") when graduation_ready is non-empty
        self.assertEqual(rprof.choose_critic_stage(tree, [], [], graduation_ready=[{"node_id": "cand_a"}]), "critic")
        self.assertEqual(rprof.choose_critic_stage(tree, [], [], graduation_ready=[]), "critic_light")

        cards = [
            {
                "family": "table_b",
                "hypothesis": "Verify cand_a on stage_b_suites",
                "basis": "graduation",
                "design": "frozen replay",
                "expected": "positive OOD",
                "falsifier": "regression",
                "when": "approved",
                "fallback": "report",
                "stage": "B",
                "track": "incubation",
                "parent": "cand_a",
                "gpus": 2,
                "config": {"suite": "table1"},
            },
            {
                "family": "fam_a1",
                "hypothesis": "Alt A 1",
                "basis": "b",
                "design": "d",
                "expected": "e",
                "falsifier": "f",
                "when": "w",
                "fallback": "fb",
                "stage": "A",
                "track": "new_mechanism",
                "parent": "baseline_stage_a",
                "gpus": 1,
                "config": {"i": 1},
            },
            {
                "family": "fam_a2",
                "hypothesis": "Alt A 2",
                "basis": "b",
                "design": "d",
                "expected": "e",
                "falsifier": "f",
                "when": "w",
                "fallback": "fb",
                "stage": "A",
                "track": "refutation",
                "parent": "baseline_stage_a",
                "gpus": 1,
                "config": {"i": 2},
            },
        ]
        clean = rp.validate_queue(cards, tree, spec, 4)
        viewed = rp.queue_view(clean, tree, spec, 4)
        self.assertEqual(viewed[0]["stage"], "B")
        self.assertEqual(viewed[0]["state"], "recheck_gate")

        # Decision stays L0 when ready Stage-B card covers stage_b_pending; escalates L2 when uncovered
        r_covered = rp.decision(tree, spec, 12, {"last_deep": 11}, viewed, cap=4)
        self.assertNotIn("stage_b_graduation", r_covered["reasons"])
        r_uncovered = rp.decision(tree, spec, 12, {"last_deep": 11}, viewed[1:], cap=4)
        self.assertEqual(r_uncovered["level"], 2)
        self.assertIn("stage_b_graduation", r_uncovered["reasons"])


if __name__ == "__main__":
    unittest.main()
