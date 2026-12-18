import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

SKILL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_DIR / "scripts"))

from http.server import ThreadingHTTPServer  # noqa: E402
import nas_bridge as nb  # noqa: E402
import reasoning_profiles as rp  # noqa: E402
import research_daemon as rd  # noqa: E402
import research_state as rs  # noqa: E402
import translate_zh as tz  # noqa: E402
import web_ui as wu  # noqa: E402


def _init_sample_project(root_dir: str, proj_name: str = "demo_proj") -> str:
    proj = os.path.join(root_dir, proj_name)
    repo = os.path.join(proj, "repo")
    os.makedirs(repo, exist_ok=True)
    eval_py = os.path.join(repo, "eval.py")
    with open(eval_py, "w", encoding="utf-8") as fh:
        fh.write("print('eval')\n")

    br = nb.NASBridge(proj, force_local=True)
    paths = rs.ar_paths(br)
    br.mkdir_p(paths["root"])
    br.mkdir_p(paths["reviews"])
    br.mkdir_p(paths["literature"])
    br.mkdir_p(os.path.join(paths["root"], "runtime"))

    eval_sha = br.sha256_file(eval_py)
    spec = {
        "title": "Demo Multimodal Alignment",
        "venue": "CVPR",
        "domain": "Multimodal",
        "project_dir": proj,
        "repo_dir": repo,
        "primary_metric": "macro_bacc",
        "direction": "maximize",
        "stage_a_min_gain": 0.005,
        "stage_a_max_primary_drop": 0.005,
        "eval_locks": {"eval.py": eval_sha},
        "github_repo": "none",
        "tracking_branch": "research/log",
        "epoch_policy": "full convergence",
    }
    br.write_json_atomic(paths["spec"], spec)
    br.write_text_atomic(paths["mission"], "# Demo Mission\nSample mission body.\n")
    br.write_text_atomic(paths["journal"], "# Journal\nInitial line.\n")
    br.write_json_atomic(paths["runtime"], {"wave": 2, "phase": "IDLE", "active_run_ids": [], "active_node_ids": []})
    br.write_text_atomic(
        os.path.join(paths["literature"], "card_calib.md"),
        "# Cross-Domain Temperature Scaling\nMechanism notes.\n",
    )
    br.write_text_atomic(
        os.path.join(paths["reviews"], "wave-001-node_parked-critic.md"),
        "## Review Wave 1\n- Verdict: **PARK**\n- Strong `domain_a_nll` calibration gain.\n",
    )

    tree = {
        "version": 1,
        "updated_at": "2026-12-17T12:00:00",
        "nodes": {
            "baseline_stage_a": {
                "node_id": "baseline_stage_a",
                "parent_id": None,
                "title": "Stage-A Baseline",
                "tier": 1,
                "stage": "A",
                "is_baseline": True,
                "status": "keep",
                "hypothesis": "Baseline reference",
                "bottleneck": "Calibration",
                "expected_signature": "Baseline",
                "falsification": "N/A",
                "metrics": {"macro_bacc": 0.70},
                "slice_metrics": {"domain_a_bacc": 0.68, "domain_a_nll": 0.62, "domain_a_brier": 0.25},
                "diagnostics": {"late_slope": "flat"},
                "run_history": [{"epochs_completed": 20, "primary_metric": 0.70, "run_id": "r0"}],
                "critic_verdict": "PIVOT",
                "strikes": 0,
                "created_at": "2026-12-17T10:00:00",
                "updated_at": "2026-12-17T10:10:00",
            },
            "node_keep": {
                "node_id": "node_keep",
                "parent_id": "baseline_stage_a",
                "title": "Spectral Margin Alignment",
                "tier": 1,
                "stage": "A",
                "is_baseline": False,
                "status": "keep",
                "hypothesis": "Align spectral margin across modalities",
                "bottleneck": "Modality gap",
                "expected_signature": "Lower cross-domain NLL",
                "falsification": "No slice gain",
                "inspiration_card": "card_calib.md",
                "metrics": {"macro_bacc": 0.735},
                "slice_metrics": {"domain_a_bacc": 0.72, "domain_a_nll": 0.54, "domain_a_brier": 0.21},
                "diagnostics": {"late_slope": "flat", "heavy_blob": [1, 2, 3]},
                "run_history": [
                    {"epochs_completed": 10, "primary_metric": 0.71, "delta_vs_baseline": 0.01, "run_id": "r1a"},
                    {"epochs_completed": 20, "primary_metric": 0.735, "delta_vs_baseline": 0.035, "run_id": "r1b"},
                ],
                "critic_verdict": "DEEPEN",
                "critic_scores": {"novelty": 4.2, "rigor": 4.5},
                "approve_stage_b": True,
                "fidelity_verified": True,
                "strikes": 0,
                "created_at": "2026-12-17T10:20:00",
                "updated_at": "2026-12-17T10:50:00",
            },
            "node_parked": {
                "node_id": "node_parked",
                "parent_id": "baseline_stage_a",
                "title": "Cross-Domain Temp Scaling",
                "tier": 1,
                "stage": "A",
                "is_baseline": False,
                "status": "parked",
                "park_reason": "slice_highlight",
                "park_priority": 4.5,
                "reopen_trigger": "Frontier stagnates or calibration bottleneck persists",
                "revisit_count": 0,
                "hypothesis": "Logit temperature scaling reduces tail NLL",
                "bottleneck": "Overconfidence on unseen domain",
                "expected_signature": "domain_a_nll <= 0.52",
                "falsification": "NLL increases",
                "metrics": {"macro_bacc": 0.712},
                "slice_metrics": {"domain_a_bacc": 0.69, "domain_a_nll": 0.50, "domain_a_brier": 0.19},
                "diagnostics": {"late_slope": "flat"},
                "run_history": [{"epochs_completed": 20, "primary_metric": 0.712, "delta_vs_baseline": 0.012, "run_id": "r2"}],
                "critic_verdict": "PARK",
                "strikes": 0,
                "created_at": "2026-12-17T10:30:00",
                "updated_at": "2026-12-17T10:55:00",
            },
            "node_evicted": {
                "node_id": "node_evicted",
                "parent_id": "orphan_missing_parent",
                "title": "Evicted Experimental Branch",
                "tier": 2,
                "stage": "A",
                "is_baseline": False,
                "status": "evicted_from_reserve",
                "park_reason": "positive_mean_trend",
                "park_priority": 2.1,
                "reopen_trigger": "Reopen if other ideas fail",
                "revisit_count": 0,
                "hypothesis": "Weak regularization variant",
                "bottleneck": "Overfitting",
                "expected_signature": "Brier drop",
                "falsification": "No drop",
                "metrics": {"macro_bacc": 0.703},
                "slice_metrics": {"domain_a_nll": 0.60},
                "diagnostics": {},
                "run_history": [],
                "critic_verdict": "PARK",
                "strikes": 0,
                "created_at": "2026-12-17T10:35:00",
                "updated_at": "2026-12-17T10:58:00",
            },
        },
        "reviews": [
            {
                "wave": 1,
                "timestamp": "2026-12-17T10:55:00",
                "node_id": "node_parked",
                "verdict": "PARK",
                "approve_stage_b": False,
                "rationale": "Strong slice highlight on NLL.",
                "directive": "Park until active frontier clears.",
                "file": "wave-001-node_parked-critic.md",
            }
        ],
    }
    br.write_json_atomic(paths["tree"], tree)
    return proj


class TestWebUIAndHITL(unittest.TestCase):
    def test_slice_directions_include_nll_brier_and_errors(self):
        for name in ("domain_a_nll", "domain_b_brier", "val_loss", "calib_ece", "mae", "rmse", "eer", "fpr", "fnr"):
            self.assertEqual(rs.slice_direction(name), "minimize", name)
        for name in ("domain_a_bacc", "macro_auroc", "visual_ablation_drop"):
            self.assertEqual(rs.slice_direction(name), "maximize", name)

    def test_hitl_lifecycle_guards_and_prompt_brace_safety(self):
        with tempfile.TemporaryDirectory() as td:
            proj = _init_sample_project(td)
            br = nb.NASBridge(proj, force_local=True)
            paths = rs.ar_paths(br)
            spec = br.read_json(paths["spec"])
            tree = br.read_json(paths["tree"])

            # Baseline cannot be pruned
            with self.assertRaises(ValueError):
                rs.add_human_directive(br, paths, spec, tree, "prune", "bad", node_id="baseline_stage_a")

            # Promote parked candidate with tricky curly braces in instruction text
            brace_text = "Explore {alpha: 0.5} and L_{reg} on domain_a_nll"
            rec = rs.add_human_directive(
                br, paths, spec, tree, "promote_reserve", brace_text, node_id="node_parked", priority="high", sticky=False
            )
            self.assertEqual(rec["status"], "active")
            tree_after = br.read_json(paths["tree"])
            self.assertEqual(tree_after["nodes"]["node_parked"]["status"], "revisiting")
            self.assertEqual(tree_after["nodes"]["node_parked"]["revisit_count"], 1)
            self.assertTrue(tree_after["nodes"]["node_parked"]["human_priority"])

            # Sticky global directive
            sticky_rec = rs.add_human_directive(
                br, paths, spec, tree_after, "guide", "Keep {beta} calibrated across waves", priority="high", sticky=True
            )

            # Summary includes HITL block
            summary = rs.format_summary_text(br, spec, tree_after)
            self.assertIn("BINDING HUMAN-IN-THE-LOOP", summary)
            self.assertIn("node_parked", summary)

            # planning_groups triggers strategy when unconsumed HITL exists even if wave has DEEPEN
            tree_after["reviews"].append({"wave": 2, "node_id": "node_keep", "verdict": "DEEPEN", "directive": "continue"})
            unconsumed = rs.get_active_human_directives(br, paths, unconsumed_only=True)
            self.assertEqual(len(unconsumed), 2)
            self.assertEqual(rp.planning_groups(tree_after, 2, {}, active_human_directives=unconsumed), [["strategy"]])

            # Prompt builders handle curly braces cleanly without KeyError
            h_block = rs.format_human_directives_block(br, paths)
            rt_paths = {
                "skill_dir": "/s",
                "state_script": "/s/rs.py",
                "lit_script": "/s/lit.py",
                "rgo_script": "/s/rgo.py",
                "state_flags": "--local",
                "rgo_flags": "",
                "edit_guidance": "edit NAS",
            }
            adv_p = rp.advisory_prompt(["strategy"], rt_paths, proj, 3, 2, [], "/tmp/n.md", [], human_directives_block=h_block)
            crit_p = rd.build_critic_prompt(rt_paths, proj, 3, [], human_directives_block=h_block)
            bld_p = rd.build_builder_prompt(rt_paths, proj, proj + "/repo", 3, 2, human_directives_block=h_block)
            for p_txt in (adv_p, crit_p, bld_p):
                self.assertIn("{alpha: 0.5}", p_txt)
                self.assertIn("Keep {beta} calibrated", p_txt)

            # Consuming wave 3 marks non-sticky consumed and keeps sticky active (with consumed_wave=3)
            consumed_n = rs.mark_human_directives_consumed(br, paths, 3)
            self.assertEqual(consumed_n, 2)
            self.assertEqual(rs.get_active_human_directives(br, paths, unconsumed_only=True), [])
            still_active = rs.get_active_human_directives(br, paths, unconsumed_only=False)
            self.assertEqual([d["id"] for d in still_active], [sticky_rec["id"]])

            # BLOCKED_EVAL_TAMPER guard prevents clear_block if eval file modified
            eval_path = os.path.join(proj, "repo", "eval.py")
            with open(eval_path, "w", encoding="utf-8") as fh:
                fh.write("print('tampered')\n")
            br.write_json_atomic(paths["runtime"], {"wave": 3, "phase": "BLOCKED_EVAL_TAMPER", "block_reason": "tampered"})
            with self.assertRaises(ValueError):
                rs.add_human_directive(br, paths, spec, tree_after, "clear_block", "let go")

            # Restore eval.py -> clear_block succeeds
            with open(eval_path, "w", encoding="utf-8") as fh:
                fh.write("print('eval')\n")
            rs.add_human_directive(br, paths, spec, tree_after, "clear_block", "restored")
            self.assertEqual(br.read_json(paths["runtime"])["phase"], "IDLE")

            # REFRAME_ALERT resolve
            br.write_json_atomic(paths["runtime"], {"wave": 3, "phase": "REFRAME_ALERT", "reframe_node_id": "node_keep", "reframe_rationale": "OOD breakthrough"})
            rs.add_human_directive(br, paths, spec, tree_after, "resolve_reframe", "Approved pivot")
            self.assertEqual(br.read_json(paths["runtime"])["phase"], "IDLE")

    def test_web_ui_http_endpoints_auth_and_security(self):
        with tempfile.TemporaryDirectory() as td:
            proj = _init_sample_project(td, "proj_alpha")
            service = wu.ResearchWebService(projects_root=td, force_local=True)
            handler_cls = wu.make_handler(service, auth_token="secret-tok-123")
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()

            def req(method, path, body=None, token="secret-tok-123"):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                headers = {}
                if token is not None:
                    headers["X-CCF-Token"] = token
                data = None
                if body is not None:
                    headers["Content-Type"] = "application/json"
                    data = json.dumps(body).encode("utf-8")
                conn.request(method, path, body=data, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                conn.close()
                return resp.status, raw

            try:
                # Static UI files allowed without token
                st, html = req("GET", "/", token=None)
                self.assertEqual(st, 200)
                self.assertIn("reserveDock", html)

                # Unauthorized API blocked with 401
                st, _ = req("GET", "/api/projects", token="wrong")
                self.assertEqual(st, 401)

                # Projects list
                st, body = req("GET", "/api/projects?refresh=1")
                self.assertEqual(st, 200)
                plist = json.loads(body)["projects"]
                self.assertEqual(len(plist), 1)
                self.assertEqual(plist[0]["parked_count"], 1)

                # Path traversal / outside root rejected with 403
                st, _ = req("GET", "/api/project?project=/etc")
                self.assertEqual(st, 403)
                st, _ = req("GET", "/api/project?project=" + td + "/proj_alpha/../outside")
                self.assertEqual(st, 403)

                # Valid project payload checks
                st, body = req("GET", "/api/project?project=" + proj)
                self.assertEqual(st, 200)
                pdata = json.loads(body)["data"]
                self.assertEqual(pdata["champion_node_id"], "node_keep")
                self.assertEqual(len(pdata["reserve_pool"]["parked"]), 1)
                self.assertEqual(len(pdata["reserve_pool"]["evicted"]), 1)
                # Ensure heavy raw diagnostics stripped in overview, NLL direction minimize (0.54 vs 0.62 -> +0.08!)
                nkeep = pdata["nodes"]["node_keep"]
                self.assertNotIn("diagnostics", nkeep)
                self.assertTrue(nkeep["has_diagnostics"])
                nll_slice = [s for s in nkeep["slice_comparisons"] if s["name"] == "domain_a_nll"][0]
                self.assertEqual(nll_slice["direction"], "minimize")
                self.assertAlmostEqual(nll_slice["delta_vs_baseline"], 0.08, places=5)

                # Node detail lazy load
                st, body = req("GET", "/api/node?project=" + proj + "&node_id=node_parked")
                self.assertEqual(st, 200)
                nd = json.loads(body)["data"]
                self.assertEqual(len(nd["reviews_full"]), 1)
                self.assertIn("Strong `domain_a_nll`", nd["reviews_full"][0]["content"])

                # Literature doc + traversal guard
                st, body = req("GET", "/api/doc?project=" + proj + "&kind=literature")
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(body)["data"]["files"][0]["name"], "card_calib.md")
                st, _ = req("GET", "/api/doc?project=" + proj + "&kind=literature&name=../spec.json")
                self.assertEqual(st, 400)

                # POST promote-reserve from bottom dock
                st, body = req("POST", "/api/hitl/promote-reserve", {"project": proj, "node_id": "node_parked", "text": "Promote from bottom pool"})
                self.assertEqual(st, 200)
                res_dir = json.loads(body)["directive"]
                self.assertEqual(res_dir["action"], "promote_reserve")

                # Verify state updated
                st, body = req("GET", "/api/project?project=" + proj)
                pdata2 = json.loads(body)["data"]
                self.assertEqual(len(pdata2["reserve_pool"]["parked"]), 0)
                self.assertEqual(len(pdata2["reserve_pool"]["revisiting"]), 1)
                self.assertEqual(pdata2["nodes"]["node_parked"]["status"], "revisiting")

                # Cancel directive via status endpoint
                st, body = req("POST", "/api/hitl/directive/status", {"project": proj, "directive_id": res_dir["id"], "status": "cancelled"})
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(body)["directive"]["status"], "cancelled")

                # Verify untranslated_count > 0 initially, then POST /api/translate drops it to 0
                st, body = req("GET", "/api/project?project=" + proj)
                pdata3 = json.loads(body)["data"]
                self.assertGreater(pdata3["untranslated_count"], 0)
                self.assertEqual(pdata3["zh_by_text"], {})

                def fake_runner(items, model, effort):
                    return ({k: "【译】" + v for k, v in items.items()}, model)

                with patch("translate_zh.translate_batch_via_codex", side_effect=fake_runner):
                    st, body = req("POST", "/api/translate", {"project": proj, "model": "gpt-6.3-astra", "effort": "low"})
                self.assertEqual(st, 200)
                tr_res = json.loads(body)
                self.assertTrue(tr_res["ok"])
                self.assertGreater(tr_res["translated"], 0)

                st, body = req("GET", "/api/project?project=" + proj)
                pdata4 = json.loads(body)["data"]
                self.assertEqual(pdata4["untranslated_count"], 0)
                self.assertIn("Spectral Margin Alignment", pdata4["zh_by_text"])
                self.assertTrue(pdata4["zh_by_text"]["Spectral Margin Alignment"].startswith("【译】"))
            finally:
                server.shutdown()
                server.server_close()

    def test_translate_zh_cache_preservation_and_prompt_chinese_rules(self):
        # 1. Language detection edge cases
        self.assertFalse(tz.needs_zh_translation(""))
        self.assertFalse(tz.needs_zh_translation("r1"))
        self.assertFalse(tz.needs_zh_translation("基于 OOF BAcc 与 NLL 的跨领域校准方案"))
        self.assertTrue(tz.needs_zh_translation("Deletion-robust multimodal alignment reduces ECE"))

        # 2. Sidecar zh_cache leaves tree.json byte-for-byte untouched & caches across runs
        with tempfile.TemporaryDirectory() as td:
            proj = _init_sample_project(td, "proj_zh")
            br = nb.NASBridge(proj, force_local=True)
            paths = rs.ar_paths(br)
            spec = br.read_json(paths["spec"])
            tree = br.read_json(paths["tree"])
            raw_tree_before = Path(paths["tree"]).read_bytes()

            calls = []

            def fake_batch(items, model, effort):
                calls.append((len(items), model, effort))
                return ({k: "中文:" + v for k, v in items.items()}, model)

            r1 = tz.translate_project(br, paths, spec, tree, model="gpt-6.3-astra", effort="low", runner=fake_batch)
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["calls"], 1)
            self.assertEqual(r1["translated"], r1["total_needed"])
            self.assertEqual(Path(paths["tree"]).read_bytes(), raw_tree_before)
            self.assertTrue(os.path.isfile(paths["zh_cache"]))

            # Second run hits cache -> 0 Codex calls
            r2 = tz.translate_project(br, paths, spec, tree, model="gpt-6.3-astra", effort="low", runner=fake_batch)
            self.assertEqual(r2["calls"], 0)
            self.assertEqual(r2["translated"], 0)

        # 3. Codex model fallback on unsupported -m
        seen_cmds = []

        def fake_run(cmd, **kwargs):
            seen_cmds.append(cmd)
            if "-m" in cmd:
                return subprocess.CompletedProcess(cmd, 1, "", "error: unsupported model gpt-6.3-astra")
            out_idx = cmd.index("-o") + 1
            with open(cmd[out_idx], "w", encoding="utf-8") as fh:
                fh.write('```json\n{"k1": "测试中文"}\n```')
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with patch("translate_zh.subprocess.run", side_effect=fake_run):
            out_map, used_model = tz.translate_batch_via_codex({"k1": "Test English sentence"}, model="gpt-6.3-astra", effort="low", codex_bin="codex")
        self.assertEqual(out_map, {"k1": "测试中文"})
        self.assertEqual(used_model, "inherit")
        self.assertEqual(len(seen_cmds), 2)
        self.assertIn("model_reasoning_effort=low", seen_cmds[0])

        # 4. Source prompts explicitly instruct Simplified Chinese output
        rt_paths = {
            "skill_dir": "/s",
            "state_script": "/s/rs.py",
            "lit_script": "/s/lit.py",
            "rgo_script": "/s/rgo.py",
            "state_flags": "--local",
            "rgo_flags": "",
            "edit_guidance": "edit NAS",
        }
        self.assertIn("Simplified Chinese", rp.advisory_prompt(["strategy"], rt_paths, "/p", 1, 1, [], "/n.md", []))
        self.assertIn("Simplified Chinese", rd.build_critic_prompt(rt_paths, "/p", 1, []))
        self.assertIn("Simplified Chinese", rd.build_builder_prompt(rt_paths, "/p", "/p/repo", 1, 1))


if __name__ == "__main__":
    unittest.main()
