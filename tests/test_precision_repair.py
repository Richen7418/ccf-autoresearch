import sys,unittest,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import research_daemon as d
TAIL="""Traceback (most recent call last):
  File "/repo/wave002.py", line 99, in residual
    raise RuntimeError('residual did not converge '+str((result.message,grad)))
RuntimeError: residual did not converge ('ABNORMAL: ', 7.638379115326721e-08)"""

class NumericalRepair(unittest.TestCase):
    def test_finite_fit_only(self):
        self.assertTrue(d.engineering_failure(TAIL))
        self.assertTrue(d.engineering_failure(TAIL.replace("ABNORMAL: ","ABNORMAL_TERMINATION_IN_LNSRCH")))
        for word in ('nan','inf','0.01','-0.2','1e309'):
            self.assertFalse(d.engineering_failure(TAIL.replace("7.638379115326721e-08",word)))
        for warning in ('OOM','lineage overlap','split mismatch','loss=nan','Newton verification failed'):
            self.assertFalse(d.engineering_failure(warning+'\n'+TAIL))
        self.assertFalse(d.engineering_failure(TAIL.replace('in residual','in evaluate')))
        self.assertFalse(d.engineering_failure(TAIL.replace('ABNORMAL: ','UNKNOWN')))
    def test_stage_and_limit(self):
        a=SimpleNamespace(approved_repair_run=[],pause_on_failure=False,server=None,config=None)
        event=dict(event='failed',failed_jobs=[dict(job_id='j')])
        data=dict(run_id='r',statuses={'j':dict(state='failed',error_tail=TAIL)})
        with patch.object(d,'run_rgo',return_value=SimpleNamespace(returncode=0,stdout=json.dumps(data))):
            self.assertFalse(d.repair_block_reason(a,'r',event,{'j':{'stage':'A'}},'mock'))
            self.assertTrue(d.repair_block_reason(a,'r',event,{'j':{'stage':'B'}},'mock'))
            a.pause_on_failure=True
            self.assertTrue(d.repair_block_reason(a,'r',event,{'j':{'stage':'A'}},'mock'))
        self.assertEqual(d.repair_attempt(dict(node_repair_counts={},repair_attempts_by_node={'j':2}),'r',['j']),3)
    def test_prompts(self):
        paths=dict(skill_dir='/skill',state_script='state',state_flags='',lit_script='lit',rgo_script='rgo',rgo_flags='',edit_guidance='')
        self.assertIn('convex_logistic.py',d.build_builder_prompt(paths,'p','r',1,2,plans=[]))
        self.assertIn('convex_logistic.py',d.build_repair_prompt(paths,'p','r',1,'id',[],'',1,2,2))

if __name__=='__main__':unittest.main()
