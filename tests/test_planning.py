"""Synthetic NAS and CLI-usage regression suite. No model, GPU or SMTP calls."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch,MagicMock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import research_planner as p
import research_state as rs
import research_daemon as d
import role_context as ctx
from test_web_ui_hitl import _init_sample_project


def cards():
    return [dict(family="method"+str(i),hypothesis="source margin "+str(i),stage="A",
            parent=None,basis="counterexample",design="matched control",expected="invariant",
            falsifier="same result",when="eligible",fallback="refute",gpus=1,
            track="high_risk" if i==2 else "new_mechanism",config={"seed":i}) for i in range(3)]


class Planning(unittest.TestCase):
    def setUp(self):
        self.spec=dict(research_mode="aggressive",development_domains=["dev"])
        self.node=dict(critic_verdict="EXPLORE",stage="A",status="completed",metrics={"m":1},
                       fidelity_verified=True)
        self.tree=dict(nodes=dict(candidate=self.node,old=dict(status="pivoted")),reviews=[
            dict(node_id="candidate",wave=7,verdict="EXPLORE",directive="[IMPL:routine] test"),
            dict(node_id="old",wave=7,verdict="PIVOT",directive="[IMPL:routine] end variant")])

    def route(self,**params):
        return p.decision(self.tree,self.spec,7,params.pop("previous",dict(last_deep=6)),[],**params)

    def test_scopes_and_priority(self):
        self.assertEqual(self.route()["level"],0)
        for scope,n in zip(p.PIVOTS,[0,1,2]):
            self.tree["reviews"][1]["pivot_scope"]=scope
            self.assertEqual(self.route()["level"],n)
        self.tree["reviews"][1]["pivot_scope"]="PIVOT_LOCAL"
        self.assertEqual(self.route(previous=dict(last_deep=2))["level"],2)
        self.assertEqual(self.route(human=[{"action":"guide"}])["level"],2)
        self.node["serendipity_flag"]=True
        self.assertEqual(self.route()["level"],2)
        self.tree["reviews"][0]["verdict"]="REFRAME"
        with self.assertRaises(ValueError): self.route()

    def test_screens_no_silent_retries(self):
        self.assertEqual(self.route(submitted=["candidate"])["screens"],[])
        self.node["fidelity_verified"]=False
        self.assertEqual(self.route()["level"],2)
        self.node["fidelity_verified"]=True
        self.spec["research_mode"]="conservative"
        self.assertFalse(self.route()["screens"])

    def test_aggressive_stagnation_including_legacy(self):
        for w in (4,5,6):
            self.tree["nodes"][str(w)]={"stage_e":dict(wave=w,signals=[])}
        self.assertIn("three_negative_screens",self.route()["reasons"])
        self.assertEqual(self.route(previous=dict(last_deep=6,stagnation_reviewed=5))["level"],0)
        self.tree["nodes"]["4"]["stage_e"]["signals"]=["macro_bacc"]
        self.assertEqual(self.route()["level"],0)

    def test_queue_integrity_and_repeat_block(self):
        a=cards()
        clean=p.validate_queue(a,self.tree,self.spec,1)
        with self.assertRaises(ValueError):
            p.queue_view(a,self.tree,self.spec,1)
        for bad in [a[:2],a+[a[1]],a+[dict(a[0],gpus=2)],a+[dict(a[2],stage="C")]]:
            with self.assertRaises(ValueError):
                p.validate_queue(bad,self.tree,self.spec,1)
        self.tree["nodes"]["new"]=dict(plan_id=clean[0]["id"])
        self.assertEqual(p.queue_view(clean,self.tree,self.spec,1)[0]["state"],"used")
        self.assertEqual(p.queue_view(clean,self.tree,self.spec,0)[1]["state"],"over_budget")
        self.assertEqual(p.node_key(dict(hypothesis=" A   B ",experiment_config={"y":4,"x":3})),
                         p.node_key(dict(hypothesis="a b",experiment_config={"x":3,"y":4})))

    def test_cli_pivot_scope_and_plan_consumption(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            proj=_init_sample_project(tmp)
            br=d.NASBridge(proj,force_local=True)
            paths=rs.ar_paths(br)
            spec=dict(br.read_json(paths["spec"]),**self.spec)
            br.write_json_atomic(paths["spec"],spec)
            tr=br.read_json(paths["tree"])
            def run(command,*args):
                ns=rs.build_parser().parse_args([command,"--project-dir",proj,"--local"]+list(args))
                return ns.func(ns)
            with patch.object(rs,"render_all_docs"):
                self.assertEqual(run("record-review","--node-id","node_keep","--verdict","PIVOT_BRANCH",
                          "--wave","3","--rationale","reason","--directive","test"),0)
                r=br.read_json(paths["tree"])["reviews"][-1]
                self.assertEqual((r["verdict"],r["pivot_scope"]),("PIVOT","PIVOT_BRANCH"))
                plan=p.validate_queue(cards(),tr,spec,1)
                info=p.snapshot(br,paths,spec,tr,3,1,[],[],dict(max_gpus=1))
                p.persist(br,info,plan,"test")
                def add(n):
                    return run("add-node","--node-id",n,"--tier","1","--title","t",
                        "--hypothesis",plan[0]["hypothesis"],"--bottleneck","b","--falsification","f",
                        "--method-family",plan[0]["family"],"--plan-id",plan[0]["id"],"--expected-signature","e")
                self.assertEqual(add("child"),0)
                self.assertEqual(add("duplicate"),2)

    def test_real_daemon_planner_with_fake_builder(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.ExitStack() as stack:
            proj=_init_sample_project(tmp)
            br=d.NASBridge(proj,force_local=True)
            paths=rs.ar_paths(br)
            rs.add_human_directive(br,paths,br.read_json(paths["spec"]),br.read_json(paths["tree"]),"guide","new idea")
            calls=[]
            def fake(prompt,*a,**kw):
                calls.append((a[4],prompt))
                if "BEGIN_QUEUE" in prompt:
                    return 0,"Implementation: routine\nBEGIN_QUEUE\n"+json.dumps(cards())+"\nEND_QUEUE",""
                rt=br.read_json(paths["runtime"])
                rt.update(phase="WAITING",active_run_ids=["fake"],active_run_id="fake",active_node_ids=["node_keep"])
                br.write_json_atomic(paths["runtime"],rt)
                return 0,"launched",""
            stack.enter_context(patch.object(sys,"argv",["research_daemon.py","--project-dir",proj,"--local",
                "--codex-mode","local","--max-waves","1","--max-gpus","1","--profile","research-max",
                "--github-repo","none","--rgo-script",__file__,"--no-email-notify"]))
            stack.enter_context(patch.object(d,"validate_mission_text",return_value=dict(ok=True,yellow=[])))
            stack.enter_context(patch.object(d,"fetch_idle_gpu_snapshot",return_value="fake"))
            stack.enter_context(patch.object(d,"count_active_gpus_across_runs",return_value=1))
            stack.enter_context(patch.object(d,"run_rgo",side_effect=AssertionError("no GPU")))
            stack.enter_context(patch.object(d,"invoke_codex_turn",side_effect=fake))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(d.main(),0)
            self.assertEqual([x[0] for x in calls],["max","medium"])
            state=br.read_json(paths["root"]+"/planning/state.json")
            self.assertEqual(len(state["queue"]),3)
            self.assertIn(state["queue"][0]["id"],calls[1][1])

    def test_token_delta_cache(self):
        lines=[]
        def put(k,**v):
            lines.append(json.dumps(dict(type="event_msg",payload=dict(type=k,**v))))
        for i in (1,2):
            put("task_started",turn_id=str(i))
            use=dict(input_tokens=1024,cached_input_tokens=512,output_tokens=123,
                     reasoning_output_tokens=20,total_tokens=1147)
            info=dict(last_token_usage=use,total_token_usage={k:v*i for k,v in use.items()},model_context_window=50000)
            for _ in range(2):put("token_count",info=info)
            put("task_complete")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"events"
            path.write_text("\n".join(lines))
            self.assertEqual([x["total_tokens"] for x in ctx.read_usage(path)],[1147,1147])
            self.assertFalse(ctx.has_room(path))
