"""Regression checks with synthetic CLI transcripts. No model calls."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from subprocess import CompletedProcess

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import research_daemon as d
import research_state as rs
from role_context import RoleContexts
import test_predispatch


class Profiles(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(set(rs.VALID_PROFILES),set(d.PROFILES))
        keys="strategy critic critic_light core routine debug final".split()
        for name, plan in (("research-max","max max high high medium medium max"),
                           ("research-ultra","ultra ultra max max high high ultra")):
            self.assertEqual(d.PROFILES[name],dict(zip(keys,plan.split())))

    def test_aggressive_preserved_through_recovery(self):
        test=test_predispatch.Recovery("test_repair_success_and_no_duplicate_if_registered")
        test.setUp()
        try:
            spec=test.br.read_json(test.paths["spec"])
            spec["research_mode"]="aggressive"
            test.br.write_json_atomic(test.paths["spec"],spec)
            self.assertEqual(test.execute([test_predispatch.receipt(),"launch"]),0)
            self.assertEqual(len(test.prompts),2)
            self.assertTrue(all("Active research policy: aggressive" in p for p in test.prompts))
        finally:
            test.doCleanups()

    def test_focus(self):
        nodes={str(i):dict(status="parked",critic_verdict="PARK") for i in range(100)}
        nodes["1"]["is_baseline"]=True
        nodes["2"]["approve_stage_b"]=True
        nodes["3"]["stage_e"]=dict(wave=42)
        nodes["4"]["parent_id"]="5"
        tree=dict(nodes=nodes,reviews=[dict(wave=42,node_id="6")])
        keep=rs.focus_for_wave(tree,dict(wave=42),["4"])
        self.assertTrue(set("123456")<=keep)
        self.assertLess(len(keep),20)
        self.assertEqual(len(nodes),100)


class Context(unittest.TestCase):
    sid="01234567-89ab-4def-8abc-0123456789ab"
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.repo=t.name
        self.ctx=RoleContexts(t.name)
        self.path=Path(t.name)/'sessions'/time.strftime('%Y/%m/%d')/('rollout-test-'+self.sid+'.jsonl')
        self.path.parent.mkdir(parents=True)
        self.header="session id: "+self.sid+"\n"
        self.write(100)
    def write(self,n):
        data=dict(type="session_meta",payload=dict(source="exec",cwd=self.repo,id=self.sid))
        info=dict(model_context_window=10000,last_token_usage=dict(input_tokens=n))
        self.path.write_text(json.dumps(data)+"\n"+json.dumps(dict(type="event_msg",payload=dict(
            type="token_count",info=info)))+"\n")
    def start(self,n,role="builder",effort="high",contract="same"):
        return self.ctx.start(role,n,self.repo,"m",effort,"shared",contract)
    def seed(self):
        self.ctx.save("builder",1,self.start(1),self.header)
    def test_separate_and_rotate(self):
        self.seed()
        for role in ("critic","final","strategy","repair","diagnosis"):
            self.assertIsNone(self.start(2,role)[0])
        for n in [2,3]:
            lease=self.start(n)
            self.assertEqual(lease[:2],(self.sid,n))
            self.ctx.save("builder",n,lease,self.header)
        self.assertIsNone(self.start(4)[0])
    def test_stale_or_large(self):
        for n,kw in [(2,dict(contract="changed")),(2,dict(effort="medium")),(1,{}),(5,{})]:
            self.seed()
            self.assertIsNone(self.start(n,**kw)[0])
        self.seed()
        self.path.unlink()
        self.assertIsNone(self.start(2)[0])
        self.write(7000)
        self.seed()
        self.assertIsNone(self.start(2)[0])
    def test_explicit_resume_and_fresh_critic(self):
        with patch.object(d,"resolve_codex_bin",return_value="mock"),patch.object(d,"run_cmd",
                return_value=CompletedProcess([],0,"ok",self.header)) as run:
            for n,role in [(1,"builder"),(2,"builder"),(3,"critic")]:
                result=d.invoke_codex_turn("current",self.repo,"local","","m","high","default",
                    context=(self.ctx,role,n,"same"),context_prefix="shared")
                self.assertEqual(result[0],0)
                args=run.call_args[0][0]
                self.assertNotIn("--last",args)
                if n==2:
                    self.assertEqual(args[-3:-1],["resume",self.sid])
                    self.assertNotIn("shared",args[-1])
                else:
                    self.assertNotIn("resume",args)
                    self.assertEqual(args[-1],"sharedcurrent")
