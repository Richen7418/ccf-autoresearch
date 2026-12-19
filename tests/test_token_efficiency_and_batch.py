import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")
if SKILL_SCRIPTS not in sys.path:
    sys.path.insert(0, SKILL_SCRIPTS)

import reasoning_profiles as rprof  # noqa: E402
import research_daemon as rd  # noqa: E402
import research_planner as rp  # noqa: E402
import research_state as rs  # noqa: E402
import role_context as rc  # noqa: E402
from nas_bridge import NASBridge  # noqa: E402


def _make_proj(tmp, mode="aggressive"):
    ar = Path(tmp) / ".autoresearch"
    (ar / "runtime").mkdir(parents=True, exist_ok=True)
    (ar / "reviews").mkdir(parents=True, exist_ok=True)
    repo = Path(tmp) / "repo"
    (repo / "research").mkdir(parents=True, exist_ok=True)
    br = NASBridge(tmp, force_local=True)
    paths = rs.ar_paths(br)
    spec = {
        "schema_version": 3,
        "title": "Token Efficiency Test",
        "venue": "ICML",
        "domain": "ML",
        "project_dir": tmp,
        "repo_dir": str(repo),
        "research_mode": mode,
        "development_domains": ["dev_a"] if mode == "aggressive" else [],
        "confirmation_domains": [],
        "primary_metric": "val_bacc",
        "direction": "maximize",
        "secondary_metrics": ["macro_auroc", "nll"],
        "stage_a_min_gain": 0.002,
        "stage_a_max_primary_drop": 0.005,
        "eval_locks": {},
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
                "metrics": {"val_bacc": 0.800, "macro_auroc": 0.850, "nll": 0.400},
            }
        },
        "reviews": [],
    }
    br.write_json_atomic(paths["spec"], spec)
    br.write_json_atomic(paths["tree"], tree)
    br.write_json_atomic(paths["runtime"], rs.normalize_runtime({"wave": 10, "phase": "IDLE"}))
    return br, paths, spec, tree


class TokenEfficiencyAndBatchTests(unittest.TestCase):
    def test_cli_cheat_sheet_matches_build_parser(self):
        parser = rs.build_parser()
        sub_action = next(a for a in parser._actions if isinstance(a, type(parser._subparsers._group_actions[0])) and getattr(a, "choices", None))
        subparsers = sub_action.choices
        # Verify every command snippet backtick block in CLI_CHEAT_SHEET references real subcommand & flags
        blocks = re.findall(r"`([^`]+)`", rs.CLI_CHEAT_SHEET)
        checked = 0
        for blk in blocks:
            tokens = blk.split()
            if not tokens:
                continue
            cmd = tokens[0]
            if cmd not in subparsers:
                continue
            sp = subparsers[cmd]
            valid_flags = set()
            for act in sp._actions:
                valid_flags.update(act.option_strings)
            for tok in tokens[1:]:
                if tok.startswith("--"):
                    # Support slash-separated shorthand like --nodes/--family/--keyword/--top-stage-e
                    for flag in tok.split("/"):
                        if flag.startswith("--"):
                            self.assertIn(
                                flag,
                                valid_flags,
                                "CLI_CHEAT_SHEET flag {} missing in subcommand '{}'".format(flag, cmd),
                            )
                            checked += 1
        self.assertGreater(checked, 20)

    def test_add_nodes_batch_atomic_rollback_and_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            br, paths, spec, tree = _make_proj(tmp, mode="aggressive")
            tree["nodes"]["inc_root"] = {
                "node_id": "inc_root",
                "parent_id": "baseline_stage_a",
                "stage": "A",
                "status": "completed",
                "critic_verdict": "INCUBATE",
                "fidelity_verified": True,
                "metrics": {"val_bacc": 0.820},
            }
            tree["nodes"]["inc_t1"] = {
                "node_id": "inc_t1",
                "parent_id": "inc_root",
                "incubation_root": "inc_root",
                "stage": "A",
                "status": "completed",
            }
            tree["nodes"]["inc_t2"] = {
                "node_id": "inc_t2",
                "parent_id": "inc_root",
                "incubation_root": "inc_root",
                "stage": "A",
                "status": "completed",
            }
            br.write_json_atomic(paths["tree"], tree)
            before_bytes = Path(paths["tree"]).read_bytes()

            # 1. Intra-batch incubation_trials overflow (2 already + 2 new = 4 > 3) -> full rollback
            bad_items = [
                {
                    "node_id": "inc_t3", "parent_id": "inc_root", "title": "t3", "tier": 1,
                    "hypothesis": "h3", "bottleneck": "b", "expected_signature": "e", "falsification": "f",
                    "method_family": "fam_a", "exploration_track": "incubation", "config": {"k": 3},
                },
                {
                    "node_id": "inc_t4", "parent_id": "inc_root", "title": "t4", "tier": 1,
                    "hypothesis": "h4", "bottleneck": "b", "expected_signature": "e", "falsification": "f",
                    "method_family": "fam_a", "exploration_track": "incubation", "config": {"k": 4},
                },
            ]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self._stdin_patch(json.dumps(bad_items)):
                    args = rs.build_parser().parse_args(["add-nodes-batch", "--project-dir", tmp, "--local", "--file", "-"])
                    self.assertEqual(args.func(args), 2)
            self.assertEqual(Path(paths["tree"]).read_bytes(), before_bytes)

            # 2. Intra-batch duplicate fingerprint -> full rollback
            dup_items = [
                {
                    "node_id": "dup_1", "parent_id": "baseline_stage_a", "title": "d1", "tier": 1,
                    "hypothesis": "same hyp", "bottleneck": "b", "expected_signature": "e", "falsification": "f",
                    "method_family": "fam_x", "exploration_track": "new_mechanism", "config": {"lr": 0.1},
                },
                {
                    "node_id": "dup_2", "parent_id": "baseline_stage_a", "title": "d2", "tier": 1,
                    "hypothesis": "same hyp", "bottleneck": "b", "expected_signature": "e", "falsification": "f",
                    "method_family": "fam_x", "exploration_track": "new_mechanism", "config": {"lr": 0.1},
                },
            ]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self._stdin_patch(json.dumps(dup_items)):
                    args = rs.build_parser().parse_args(["add-nodes-batch", "--project-dir", tmp, "--local", "--file", "-"])
                    self.assertEqual(args.func(args), 2)
            self.assertEqual(Path(paths["tree"]).read_bytes(), before_bytes)

            # 3. Clean multi-node batch succeeds and writes both nodes atomically
            good_items = [
                bad_items[0],
                {
                    "node_id": "fresh_1", "parent_id": "baseline_stage_a", "title": "f1", "tier": 1,
                    "hypothesis": "new hyp", "bottleneck": "b", "expected_signature": "e", "falsification": "f",
                    "method_family": "fam_new", "exploration_track": "new_mechanism", "config": {"lr": 0.05},
                },
            ]
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                with self._stdin_patch(json.dumps(good_items)):
                    args = rs.build_parser().parse_args(["add-nodes-batch", "--project-dir", tmp, "--local", "--file", "-"])
                    self.assertEqual(args.func(args), 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["added_count"], 2)
            after_tree = br.read_json(paths["tree"])
            self.assertIn("inc_t3", after_tree["nodes"])
            self.assertIn("fresh_1", after_tree["nodes"])

    def test_record_review_batch_atomic_rollback_deferred_eviction_and_reframe(self):
        with tempfile.TemporaryDirectory() as tmp:
            br, paths, spec, tree = _make_proj(tmp, mode="aggressive")
            # Fill 8 parked nodes (cap=8) + 2 unreviewed completed nodes (n_park, n_rf) + 1 Tier-1 unverified (n_unv)
            for i in range(8):
                nid = "p_" + str(i)
                tree["nodes"][nid] = {
                    "node_id": nid, "parent_id": "baseline_stage_a", "stage": "A", "tier": 1,
                    "status": "parked", "park_priority": 3.0 + 0.1 * i,
                    "metrics": {"val_bacc": 0.810 + 0.001 * i, "macro_auroc": 0.860 + 0.001 * i, "nll": 0.350},
                    "updated_at": "2026-12-19T01:00:00",
                }
            tree["nodes"]["n_park"] = {
                "node_id": "n_park", "parent_id": "baseline_stage_a", "stage": "A", "tier": 1,
                "status": "completed", "fidelity_verified": True,
                "metrics": {"val_bacc": 0.840, "macro_auroc": 0.900, "nll": 0.300},
            }
            tree["nodes"]["n_rf"] = {
                "node_id": "n_rf", "parent_id": "baseline_stage_a", "stage": "A", "tier": 1,
                "status": "completed", "fidelity_verified": True,
                "metrics": {"val_bacc": 0.850, "macro_auroc": 0.910, "nll": 0.290},
            }
            tree["nodes"]["n_unv"] = {
                "node_id": "n_unv", "parent_id": "baseline_stage_a", "stage": "A", "tier": 1,
                "status": "completed", "fidelity_verified": False,
                "metrics": {"val_bacc": 0.700},
            }
            br.write_json_atomic(paths["tree"], tree)
            before_bytes = Path(paths["tree"]).read_bytes()

            # 1. Batch fails on n_unv KILL (Pre-Kill Fidelity Gate) -> ZERO stray review files!
            bad_revs = [
                {"wave": 11, "node_id": "n_park", "verdict": "PARK", "rationale": "ok", "directive": "d"},
                {"wave": 11, "node_id": "n_unv", "verdict": "KILL", "rationale": "bad", "directive": "d"},
            ]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self._stdin_patch(json.dumps(bad_revs)):
                    args = rs.build_parser().parse_args(["record-review-batch", "--project-dir", tmp, "--local", "--file", "-"])
                    self.assertEqual(args.func(args), 2)
            self.assertEqual(Path(paths["tree"]).read_bytes(), before_bytes)
            self.assertEqual(list(Path(paths["reviews"]).glob("*.md")), [])

            # 2. Mixed batch: PARK + REFRAME + DEEPEN(p_0) -> deferred eviction runs ONCE at end so p_0 is NOT evicted!
            good_revs = [
                {"wave": 11, "node_id": "n_park", "verdict": "PARK", "park_priority": 5.0, "rationale": "park hi", "directive": "d1"},
                {"wave": 11, "node_id": "p_0", "verdict": "DEEPEN", "approve_stage_b": True, "fidelity_verified": True, "rationale": "promote", "directive": "d2"},
                {"wave": 11, "node_id": "n_rf", "verdict": "REFRAME", "rationale": "breakthrough", "directive": "d3"},
            ]
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                with self._stdin_patch(json.dumps(good_revs)):
                    args = rs.build_parser().parse_args(["record-review-batch", "--project-dir", tmp, "--local", "--file", "-"])
                    self.assertEqual(args.func(args), 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["recorded_count"], 3)
            self.assertTrue(payload["reframe_triggered"])
            self.assertEqual(payload["evicted_from_reserve"], [])
            after_tree = br.read_json(paths["tree"])
            # All 3 sibling reviews preserved
            self.assertEqual(len(after_tree["reviews"]), 3)
            self.assertEqual(after_tree["nodes"]["p_0"]["status"], "completed")
            self.assertTrue(after_tree["nodes"]["p_0"]["approve_stage_b"])
            self.assertEqual(br.read_json(paths["runtime"])["phase"], "REFRAME_ALERT")
            self.assertEqual(len(list(Path(paths["reviews"]).glob("*.md"))), 3)

    def test_query_tool_and_lossless_l1_directives_and_family_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            br, paths, spec, tree = _make_proj(tmp, mode="aggressive")
            # Add 18 distinct method families -> L1 index must cap at 15 with overflow pointer
            for i in range(18):
                nid = "fnode_" + str(i)
                tree["nodes"][nid] = {
                    "node_id": nid,
                    "parent_id": "baseline_stage_a",
                    "stage": "A",
                    "status": "completed",
                    "critic_verdict": "PIVOT",
                    "method_family": "fam_{:02d}".format(i),
                    "registered_wave": i + 1,
                    "title": "Title {}".format(i),
                    "hypothesis": "Unique hypothesis keyword_{}".format(i),
                    "metrics": {"val_bacc": 0.800 + 0.001 * i},
                    "stage_e": {"gains": {"macro_bacc": -0.01 + 0.001 * i, "macro_auroc": 0.01}, "signals": ["macro_auroc"]},
                }
            # Old wave directive (wave=2) for a starved_p0 node MUST remain verbatim!
            long_dir_starved = "EXACT_STARVED_FORMULA_" + ("A" * 300)
            long_dir_old = "SUPERSEDED_OLD_DIR_" + ("B" * 300)
            tree["nodes"]["starved_n"] = {
                "node_id": "starved_n", "parent_id": "baseline_stage_a", "stage": "A",
                "status": "completed", "critic_verdict": "INCUBATE", "approved_wave": 2,
                "method_family": "fam_starved", "registered_wave": 2,
                "metrics": {"val_bacc": 0.85},
            }
            tree["reviews"] = [
                {"wave": 2, "node_id": "starved_n", "verdict": "INCUBATE", "directive": long_dir_starved, "file": "w2-s.md"},
                {"wave": 3, "node_id": "fnode_0", "verdict": "PIVOT", "directive": long_dir_old, "file": "w3-f0.md"},
            ] + [
                {"wave": 10, "node_id": "fnode_" + str(k), "verdict": "PIVOT", "directive": "short " + str(k), "file": "w10.md"}
                for k in range(1, 7)
            ]
            br.write_json_atomic(paths["tree"], tree)
            rt = rs.normalize_runtime({"wave": 10, "phase": "IDLE"})
            summary = rs.format_summary_text(br, spec, tree, runtime=rt, max_gpus=4)
            self.assertIn("L1 Method Family Index (15/19", summary)
            self.assertIn("(+4 older families omitted", summary)
            # Starved old directive stays 100% verbatim
            self.assertIn(long_dir_starved, summary)
            # Superseded old directive (fnode_0) is not even in tail-5; test when in tail-5:
            tree["reviews"] = [
                {"wave": 2, "node_id": "starved_n", "verdict": "INCUBATE", "directive": long_dir_starved, "file": "w2-s.md"},
                {"wave": 3, "node_id": "fnode_0", "verdict": "PIVOT", "directive": long_dir_old, "file": "w3-f0.md"},
            ]
            br.write_json_atomic(paths["tree"], tree)
            summary2 = rs.format_summary_text(br, spec, tree, runtime=rt, max_gpus=4)
            self.assertIn(long_dir_starved, summary2)
            self.assertNotIn(long_dir_old, summary2)
            self.assertIn("[full: reviews/w3-f0.md]", summary2)

            # Query tool checks (--nodes, --family, --keyword, --top-stage-e)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                args = rs.build_parser().parse_args([
                    "query", "--project-dir", tmp, "--local",
                    "--family", "fam_05", "--keyword", "keyword_17", "--top-stage-e", "2", "--include-reviews",
                ])
                self.assertEqual(args.func(args), 0)
            q_out = out.getvalue()
            self.assertIn("fnode_17", q_out)
            self.assertIn("fnode_16", q_out)
            # Also direct family query
            out2 = io.StringIO()
            with contextlib.redirect_stdout(out2):
                args2 = rs.build_parser().parse_args(["query", "--project-dir", tmp, "--local", "--family", "fam_05"])
                self.assertEqual(args2.func(args2), 0)
            self.assertIn("fnode_5", out2.getvalue())

    def test_starved_p0_with_existing_directive_stays_l0_and_lit_cadence_intact(self):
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
                    "node_id": "cand_p0", "parent_id": "baseline_stage_a", "stage": "A",
                    "status": "completed", "critic_verdict": "INCUBATE",
                    "approved_wave": 5, "registered_wave": 4,
                    "method_family": "fam_a", "exploration_track": "new_mechanism",
                    "critic_directive": "[IMPL:core] run matched ablation X",
                },
            },
            "reviews": [{"wave": 5, "node_id": "cand_p0", "verdict": "INCUBATE", "directive": "[IMPL:core] run matched ablation X"}],
        }
        # Concrete directive exists -> does NOT trigger wasteful L2 starved_p0!
        r = rp.decision(tree, spec, 7, {"last_deep": 6}, [], cap=4)
        self.assertNotIn("starved_p0", r["reasons"])
        # Directive requesting [NEW_IDEA] -> STILL triggers L2 starved_p0!
        tree["nodes"]["cand_p0"]["critic_directive"] = "[NEW_IDEA] rethink mechanism"
        r2 = rp.decision(tree, spec, 7, {"last_deep": 6}, [], cap=4)
        self.assertEqual(r2["level"], 2)
        self.assertIn("starved_p0", r2["reasons"])
        # five_wave_review still triggers L2 unconditionally
        tree["nodes"]["cand_p0"]["critic_directive"] = "[IMPL:core] run matched ablation X"
        r3 = rp.decision(tree, spec, 11, {"last_deep": 6}, [], cap=4)
        self.assertEqual(r3["level"], 2)
        self.assertIn("five_wave_review", r3["reasons"])

    def test_conservative_critic_light_routing_and_stable_contract_key(self):
        self.assertEqual(rc.MAX_AGE, 28 * 60)
        spec = {
            "research_mode": "aggressive",
            "primary_metric": "val_bacc",
            "direction": "maximize",
            "stage_a_min_gain": 0.002,
            "stage_b_suites": ["t1"],
            "stage_c_blind_suites": [],
            "scheduling": {"max_active_focus": 3},
        }
        k1 = rp.contract_key(spec)
        k2 = rp.contract_key(dict(spec, updated_at="2026-12-19T12:00:00", extra_note="harmless"))
        k3 = rp.contract_key(dict(spec, stage_b_suites=["t1", "t2"]))
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)

        tree = {
            "nodes": {
                "baseline_stage_a": {"node_id": "baseline_stage_a", "stage": "A", "is_baseline": True, "metrics": {"val_bacc": 0.80}},
                "old_leader": {
                    "node_id": "old_leader", "stage": "A", "status": "completed", "critic_verdict": "INCUBATE",
                    "stage_e": {"gains": {"macro_bacc": 0.005, "macro_auroc": 0.040, "worst_domain": 0.015}, "signals": ["macro_bacc", "macro_auroc"]},
                },
                "neg_routine": {
                    "node_id": "neg_routine", "stage": "A", "tier": 1, "status": "completed",
                    "metrics": {"val_bacc": 0.799},
                    "stage_e": {"gains": {"macro_bacc": -0.012, "macro_auroc": 0.020, "worst_domain": -0.005}, "signals": ["macro_auroc"]},
                },
                "two_sig": {
                    "node_id": "two_sig", "stage": "A", "tier": 1, "status": "completed",
                    "metrics": {"val_bacc": 0.799},
                    "stage_e": {"gains": {"macro_bacc": -0.001, "macro_auroc": 0.025, "worst_domain": 0.012}, "signals": ["macro_auroc", "worst_domain"]},
                },
                "new_auc_leader": {
                    "node_id": "new_auc_leader", "stage": "A", "tier": 1, "status": "completed",
                    "metrics": {"val_bacc": 0.799},
                    "stage_e": {"gains": {"macro_bacc": -0.005, "macro_auroc": 0.055, "worst_domain": -0.002}, "signals": ["macro_auroc"]},
                },
            },
            "reviews": [],
        }
        self.assertEqual(rprof.choose_critic_stage(tree, ["neg_routine"], [{"outcome": "done"}], spec=spec), "critic_light")
        self.assertEqual(rprof.choose_critic_stage(tree, ["two_sig"], [{"outcome": "done"}], spec=spec), "critic")
        self.assertEqual(rprof.choose_critic_stage(tree, ["new_auc_leader"], [{"outcome": "done"}], spec=spec), "critic")
        self.assertEqual(rprof.choose_critic_stage(tree, ["neg_routine"], [{"outcome": "done"}], graduation_ready=[{"node_id": "neg_routine"}], spec=spec), "critic")

        # Audit table renders cleanly
        tbl = rd.build_zero_token_audit_table(tree, spec, ["old_leader", "neg_routine"])
        self.assertIn("0-Token Audit Table", tbl)
        self.assertIn("old_leader", tbl)
        self.assertIn("neg_routine", tbl)

    @staticmethod
    @contextlib.contextmanager
    def _stdin_patch(text):
        old = sys.stdin
        sys.stdin = io.StringIO(text)
        try:
            yield
        finally:
            sys.stdin = old


if __name__ == "__main__":
    unittest.main()
