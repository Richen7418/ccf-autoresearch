"""Exercise the real daemon loop on a disposable NAS tree. No model, SMTP or GPU calls."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import research_daemon as d
import research_state as rs
import check_attention as ca
from test_web_ui_hitl import _init_sample_project

LEGACY = ("Wave 007 was **not dispatched**. The proposed mixture adds nested fits "
          "beyond the group-order depths covered by the archived reference table.")


def receipt(action="repair", **kwargs):
    record = dict(action=action, reason="Missing deeper reference group orders.", submitted=False)
    record.update(kwargs)
    return "CCF_NO_DISPATCH " + json.dumps(record)


class Recovery(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.proj = _init_sample_project(td.name)
        self.br = d.NASBridge(self.proj, force_local=True)
        self.paths = rs.ar_paths(self.br)
        self.clock = 1000.0
        self.prompts = []
        self.stdout = io.StringIO()
        self.mail = MagicMock()
        self.mail.load_email_config.return_value = dict(configured=True,host="mock",port=0,events=[])
        self.mail.send_alert.return_value = dict(ok=True,skipped="mock")
        self.guide()

    def guide(self):
        rs.add_human_directive(self.br,self.paths,self.br.read_json(self.paths["spec"]),
                              self.br.read_json(self.paths["tree"]),"guide","keep source-only")

    def runtime(self):
        return self.br.read_json(self.paths["runtime"])

    def pending(self):
        return rs.get_active_human_directives(self.br,self.paths,unconsumed_only=True)

    def execute(self, outputs, *options):
        items = iter(outputs)
        def fake_turn(prompt,*a,**kw):
            self.prompts.append(prompt)
            response = next(items)
            if callable(response):
                response = response()
            if response == "launch":
                rt = self.runtime()
                rt.update(active_run_ids=["job1"],active_run_id="job1",active_node_ids=["node_keep"],phase="WAITING")
                self.br.write_json_atomic(self.paths["runtime"],rt)
            return 0,response,""
        argv = ["research_daemon.py","--project-dir",self.proj,"--local","--codex-mode","local",
                "--max-waves","1","--max-hours","1","--max-gpus","1","--profile","research-max",
                "--rgo-script",__file__] + list(options)
        with contextlib.ExitStack() as st:
            st.enter_context(patch.object(sys,"argv",argv))
            st.enter_context(contextlib.redirect_stdout(self.stdout))
            st.enter_context(patch.object(d.time,"time",side_effect=lambda:self.clock))
            st.enter_context(patch.object(d,"notify_email",self.mail))
            st.enter_context(patch.object(d,"validate_mission_text",return_value={"ok":True,"yellow":[]}))
            st.enter_context(patch.object(d,"planning_groups",return_value=[]))
            st.enter_context(patch.object(d,"fetch_idle_gpu_snapshot",return_value="test"))
            st.enter_context(patch.object(d,"count_active_gpus_across_runs",return_value=1))
            st.enter_context(patch.object(d,"run_rgo",side_effect=AssertionError("no job control in tests")))
            st.enter_context(patch.object(d,"invoke_codex_turn",side_effect=fake_turn))
            return d.main()

    def category(self):
        return self.mail.send_alert.call_args[1]["category"]

    def test_wave007_repair_then_pivot_success(self):
        self.assertEqual(self.execute([LEGACY,receipt(),"launch"]),0)
        rt = self.runtime()
        self.assertEqual(rt["wave"],3)
        self.assertEqual(rt["active_run_ids"],["job1"])
        self.assertEqual([i["mode"] for i in rt["predispatch"]["attempts"]],["repair","alternative"])
        self.assertIn("original reference",self.prompts[1])
        self.assertIn("DIFFERENT",self.prompts[2])
        self.assertTrue(all("keep source-only" in p for p in self.prompts))
        self.assertFalse(self.pending())

    def test_repair_success_and_no_duplicate_if_registered(self):
        self.assertEqual(self.execute([receipt(),"launch"]),0)
        self.assertEqual(len(self.prompts),2)
        self.assertEqual(self.runtime()["active_run_ids"],["job1"])

    def test_alternative_directly(self):
        self.assertEqual(self.execute([receipt("alternative"),"launch"]),0)
        self.assertIn("DIFFERENT",self.prompts[1])

    def test_exhaustion_pauses_and_preserves_directives(self):
        self.assertEqual(self.execute([LEGACY,receipt(),receipt()]),3)
        rt = self.runtime()
        self.assertEqual(rt["phase"],"BLOCKED_PRE_DISPATCH")
        self.assertEqual(rt["wave"],2)
        self.assertTrue(self.pending())
        self.assertEqual(self.category(),"needs_confirmation")
        self.assertEqual(self.mail.send_alert.call_count,1)
        self.assertNotIn("Daemon finished cleanly",self.stdout.getvalue())
        self.assertEqual(self.execute([]),3)
        self.assertEqual(len(self.prompts),3)

    def test_pause_mode(self):
        self.assertEqual(self.execute([LEGACY],"--pause-on-failure"),3)
        self.assertEqual(self.category(),"needs_confirmation")

    def test_explicit_limit(self):
        self.assertEqual(self.execute([receipt(),receipt()],"--max-predispatch-recoveries","1"),3)
        self.assertEqual(len(self.prompts),2)

    def test_deadline_during_builder(self):
        def ran_out():
            self.clock+=3601
            return receipt()
        self.assertEqual(self.execute([ran_out]),0)
        self.assertEqual(self.category(),"deadline")
        self.assertEqual(self.runtime()["phase"],"IDLE")
        self.assertEqual(self.runtime()["wave"],2)
        self.assertTrue(self.pending())

    def test_guard_blocks_changed_lock(self):
        def tamper():
            (Path(self.proj)/"repo/eval.py").write_text("# changed\n")
            return receipt()
        self.assertEqual(self.execute([tamper]),6)
        self.assertEqual(self.runtime()["phase"],"BLOCKED_EVAL_TAMPER")
        self.assertEqual(self.category(),"needs_confirmation")

    def test_directive_arriving_during_recovery(self):
        def incoming():
            self.guide()
            return receipt()
        self.assertEqual(self.execute([incoming]),3)
        self.assertEqual(len(self.pending()),2)

    def test_unknown_submission(self):
        self.assertEqual(self.execute(["submitted but registry update uncertain"]),3)
        self.assertEqual(self.category(),"needs_confirmation")

    def test_conflicting_evidence(self):
        for s in ("Submission status unknown", "It may have been dispatched", "Approval required"):
            self.assertEqual(d.no_dispatch_decision(LEGACY+" "+s)[0],"review")
            self.assertEqual(d.no_dispatch_decision(receipt(reason=s))[0],"review")

    def test_done_requires_report(self):
        self.assertEqual(self.execute([receipt("complete",report="research/missing.md")]),3)

    def test_finished_report(self):
        f=Path(self.proj)/"repo/research/final.md"
        f.parent.mkdir(exist_ok=True)
        f.write_text("Final source-only report.")
        self.assertEqual(self.execute([receipt("complete",reason="All work delivered",report="research/final.md")]),0)
        self.assertEqual(self.category(),"finished")
        self.assertEqual(self.runtime()["phase"],"FINISHED")
        self.assertEqual(self.runtime()["wave"],2)

    def test_dry_run(self):
        before=self.runtime()
        self.assertEqual(self.execute([LEGACY],"--dry-run"),0)
        self.assertEqual(self.runtime(),before)
        self.mail.send_alert.assert_not_called()

    def test_remote_header(self):
        self.assertEqual(d.no_dispatch_decision("Server: test NAS Log: fake\n"+LEGACY)[0],"repair")

    def test_classifier(self):
        for s in ("", "PAUSE_FOR_REVIEW\n"+LEGACY, receipt(submitted=True),
                  receipt(reason="lineage overlap"),"OOM\n"+receipt(), receipt()+"\n"+receipt(),
                  receipt(reason="evaluation lock mismatch"),receipt("review"),"CCF_NO_DISPATCH {}"):
            self.assertEqual(d.no_dispatch_decision(s)[0],"review",s)

    def test_attention_legacy_and_live(self):
        def status(phase="BUILDING",live=False,expired=False):
            return ca.classify(dict(phase=phase,live=live,expired=expired,active=[],wave=7,entries=logs))["status"]
        logs=[("t1","Builder finished Wave 007 without registering active_run_ids (phase=BUILDING). Pausing daemon cleanly."),
              ("t2","Daemon finished cleanly after 1 wave(s).")]
        self.assertEqual(status(),"needs_confirmation")
        self.assertEqual(status(expired=True),"deadline")
        self.assertEqual(status("FINISHED"),"finished")
        logs[:]=[("t3","Wave 007 pre-dispatch repair (1/2).")]
        self.assertEqual(status(live=True),"running")
        self.assertEqual(status("BLOCKED_PRE_DISPATCH"),"needs_confirmation")
        self.assertEqual(status(),"unexpected_stop")

if __name__=="__main__":
    unittest.main()
