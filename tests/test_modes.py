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
import research_state as state
import research_policy as policy


class Modes(unittest.TestCase):
    def test_new_requires_explicit_choice(self):
        self.assertTrue(policy.mode_issues({}))
        for mode in policy.MODES:
            m = {"research_mode": mode}
            self.assertTrue(policy.mode_issues(m))
            m["mode_confirmed_by_user"] = "true"
            self.assertFalse(policy.mode_issues(m))
            self.assertTrue(policy.mode_issues(m, daemon_args=argparse.Namespace(research_mode="other")))
            self.assertTrue(policy.mode_issues(dict(m, development_domains=["a"], confirmation_domains=["A"])))
        self.assertFalse(policy.mode_issues({}, {"schema_version": 2}))
        self.assertTrue(policy.mode_issues({}, {"schema_version": 3}))
        self.assertTrue(state.parse_mission_frontmatter("---\nresearch_mode: conservative\nresearch_mode: aggressive\n---")[3])

    def test_screen_requires_authorized_panel_and_fidelity(self):
        n = dict(stage="A", status="completed", metrics={"gain": -0.4}, fidelity_verified=True)
        a = dict(research_mode="aggressive", development_domains=["dev"])
        self.assertFalse(policy.screening_issues(a,n,["dev"]))
        self.assertTrue(policy.screening_issues(a,n,["final"]))
        self.assertTrue(policy.screening_issues(a,dict(n,fidelity_verified=False),["dev"]))
        self.assertTrue(policy.screening_issues(dict(a,research_mode="conservative"),n,["dev"]))
        self.assertTrue(policy.screening_issues(a,dict(n,diagnostics={"stability":{"catastrophic_collapse":True}}),["dev"]))

    def test_signal_and_malformed_panel(self):
        data = {"a": {"s1":dict(bacc=-.02,auroc=.01),"s2":dict(bacc=-.01,auroc=.01)}}
        self.assertEqual(policy.signal_summary(data,dict(macro_bacc=.003,macro_auroc=.005))["signals"],["macro_auroc"])
        with self.assertRaises(ValueError):
            policy.signal_summary(dict(data,b={}),dict(single_source=.005))
        data["a"]["s1"]["bacc"]=float("nan")
        with self.assertRaises(ValueError):
            policy.signal_summary(data,dict(single_source=.005))

    def test_switch_preserves_tree_and_reviews(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root=Path(temp)
            ar=root/".autoresearch"
            (ar/"runtime").mkdir(parents=True)
            def put(k,v): (ar/k).write_text(json.dumps(v))
            spec=dict(project_dir=temp,repo_dir=temp+"/repo",schema_version=2)
            put("spec.json",spec)
            put("tree.json",{"nodes":{"n":{"stage":"A"}},"reviews":[{"wave":1}]})
            orig=(ar/"tree.json").read_bytes()
            (ar/"mission.md").write_text("legacy")
            draft=root/"new.md"
            draft.write_text("---\nproject_dir: "+temp+"\nrepo_dir: "+temp+"/repo\nresearch_mode: aggressive\nmode_confirmed_by_user: true\ndevelopment_domains: [dev]\n---\n")
            args=state.build_parser().parse_args(["switch-mode","--project-dir",temp,"--local","--research-mode","aggressive","--after-wave","1","--mission-file",str(draft)])
            put("runtime/state.json",dict(phase="WAITING",wave=1,active_run_ids=["running"]))
            self.assertEqual(args.func(args),2)
            put("runtime/state.json",dict(phase="WAITING",wave=1,active_run_ids=[]))
            with patch.object(state,"validate_mission_text",return_value={"ok":True}),patch.object(state,"verify_eval_locks",return_value=(True,[])):
                self.assertEqual(args.func(args),0)
            new=json.loads((ar/"spec.json").read_text())
            self.assertEqual(new["research_mode"],"aggressive")
            self.assertEqual((Path(new["mode_history"][0]["backup"])/"mission.md").read_text(),"legacy")
            self.assertEqual((ar/"tree.json").read_bytes(),orig)
            self.assertTrue(policy.mode_issues(dict(research_mode="aggressive", mode_confirmed_by_user="true",confirmation_domains=["dev"]),new))

    def test_incubation_limits_and_verdict_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),patch.object(state,"render_all_docs"):
            ar=Path(tmp)/".autoresearch"
            ar.mkdir()
            n=dict(stage="A",status="completed",tier=1,title="Idea",metrics={"gain":-.2})
            (ar/"tree.json").write_text(json.dumps(dict(nodes={"parent":n}, reviews=[])))
            def run(cmd,*args):
                a=state.build_parser().parse_args([cmd,"--project-dir",tmp,"--local"]+list(args))
                return a.func(a)
            review=["record-review","--node-id","parent","--wave","8","--verdict","INCUBATE","--fidelity-verified","--rationale","r","--directive","d"]
            for mode,rc in (("conservative",2),("aggressive",0)):
                (ar/"spec.json").write_text(json.dumps(dict(research_mode=mode)))
                self.assertEqual(run(*review),rc)
            self.assertEqual(run(*review,"--approve-stage-b"),2)
            for i in range(4):
                result=run("add-node","--parent-id","parent","--node-id","trial"+str(i),"--title","t","--tier","1",
                           "--hypothesis","h","--bottleneck","b","--expected-signature","s","--falsification","f")
                self.assertEqual(result,0 if i<3 else 2)
            nodes=json.loads((ar/"tree.json").read_text())["nodes"]
            self.assertFalse(nodes['parent']['approve_stage_b'])
            self.assertNotIn('trial3',nodes)
