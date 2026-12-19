#!/usr/bin/env python3
"""macOS session-only research attention watcher. No LLM calls or automatic replies."""
import argparse, hashlib, json, os, plistlib, re, subprocess, sys, time, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home()/'.codex'/'research-alerts'
ALERTS = {'needs_confirmation','unexpected_stop'}
END = {'finished','deadline'}

def paths(server, project):
    key=hashlib.sha256(((server or 'auto')+'\n'+project.rstrip('/')).encode()).hexdigest()[:16]
    return 'local.ccf.research.'+key, BASE/key

def write(path, obj):
    tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(obj,ensure_ascii=False))
    os.replace(tmp,path)

def probe(cfg):
    try:
        cmd=[sys.executable,'-B',str(HERE/'check_attention.py'),
             '--project-dir',cfg['project'],'--session',cfg['session']]
        if cfg.get('server'):
            cmd.extend(['--server',cfg['server']])
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=38)
        if p.returncode==0:
            result=json.loads(p.stdout)
            if result.get('status') in ALERTS|END|{'running'}:
                return result
    except (OSError,ValueError,subprocess.SubprocessError):
        pass
    return {'status':'unavailable'}

def action(snapshot,previous):
    status=snapshot['status']
    if status in END:return 'finish'
    if status not in ALERTS or not snapshot.get('event_id'):return 'quiet'
    return 'quiet' if snapshot['event_id']==previous else 'alert'

def call(cmd,timeout=10):
    try:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
        return p.returncode,p.stdout.strip()
    except (OSError,subprocess.SubprocessError):
        return -1,''

def unlocked():
    js=('ObjC.import("CoreGraphics");'
        'var s=ObjC.deepUnwrap($.CGSessionCopyCurrentDictionary());'
        's && !s.CGSSessionScreenIsLocked && s.kCGSessionOnConsoleKey!==false ? "yes":"no"')
    rc,text=call(['/usr/bin/osascript','-l','JavaScript','-e',js])
    return rc==0 and text=='yes'

def open_chat(thread):
    url='codex://threads/'+str(uuid.UUID(thread))
    rc,_=call(['/usr/bin/open','-b','com.openai.codex',url])
    if rc:
        rc,_=call(['/usr/bin/open',url])
    js=('ObjC.import("AppKit"); var w=$.NSWorkspace.sharedWorkspace;'
        'for(var i=0;i<12;i++){if(ObjC.unwrap(w.frontmostApplication.bundleIdentifier)==="com.openai.codex")break;delay(0.2)};'
        'ObjC.unwrap(w.frontmostApplication.bundleIdentifier)==="com.openai.codex"?"yes":"no"')
    check,text=call(['/usr/bin/osascript','-l','JavaScript','-e',js])
    return dict(open_rc=rc,app_front=check==0 and text=='yes')

DIALOG="""on run argv
    activate
    set answer to display dialog (item 1 of argv) with title (item 2 of argv) buttons {"稍后提醒", "已知晓", "打开会话"} default button "打开会话" giving up after (item 3 of argv as integer)
    if gave up of answer then return "timeout"
    return button returned of answer
end run"""

def alert(cfg,snapshot,record,save):
    title='科研任务需要确认' if snapshot['status']=='needs_confirmation' else '科研守护进程意外退出'
    job=', '.join(str(x) for x in snapshot.get('active',[])[:3])
    job=re.sub(r'[^a-zA-Z0-9_., -]','',job)[:100]
    body=(job or cfg['session'])+' 已暂停。请回到原会话处理。点“已知晓”只关闭本次提醒，不批准重跑。'
    script='on run argv\n display notification (item 1 of argv) with title (item 2 of argv)\nend run'
    record['notification_rc']=call(['/usr/bin/osascript','-e',script,body,title])[0]
    record.update(open_chat(cfg['thread']))
    save()
    seconds=min(65,cfg['until']-int(time.time())-1)
    if seconds<=0:return False
    rc,choice=call(['/usr/bin/osascript','-e',DIALOG,body,title,str(seconds)],seconds+5)
    record['dialog_rc']=rc
    record['choice']=choice if not rc and choice in ('已知晓','打开会话','稍后提醒','timeout') else 'error'
    if record['choice']=='打开会话' and time.time()<cfg['until']:
        record.update(open_chat(cfg['thread']))
        return record['open_rc']==0 and record['app_front']
    return record['choice']=='已知晓'

def watch(folder):
    cfg=json.loads((folder/'config.json').read_text())
    state=folder/'status.json'
    old=json.loads(state.read_text()) if state.exists() else {}
    if old.get('thread')!=cfg['thread'] or old.get('version')!=2:old={}
    previous=cfg.get('ack') or old.get('last_alert')
    delivery=old.get('delivery') or {}
    def save():
        write(state,dict(version=2,thread=cfg['thread'],checked=checked,status=snap['status'],
                         last_alert=previous,until=cfg['until'],wave=snap.get('wave'),delivery=delivery))
    while time.time()<cfg['until']:
        snap=probe(cfg)
        checked=int(time.time())
        if checked>=cfg['until']:break
        task=action(snap,previous)
        if task=='alert':
            event=snap['event_id']
            if delivery.get('event')!=event:
                delivery=dict(event=event,first_seen=checked,attempts=0)
            if checked>=delivery.get('retry_at',0):
                if not unlocked():
                    delivery['deferred']=True
                else:
                    delivery=dict(event=event,first_seen=delivery['first_seen'],
                                  attempts=delivery['attempts']+1,attempted_at=checked)
                    if alert(cfg,snap,delivery,save):
                        previous=event
                        delivery['acknowledged_at']=int(time.time())
                    else:
                        delay=600 if delivery.get('choice') in ('稍后提醒','timeout') else 180
                        delivery['retry_at']=int(time.time())+delay
        save()
        if task=='finish':return
        time.sleep(max(0,min(90-(time.time()-checked),cfg['until']-time.time())))
    checked=int(time.time())
    snap=dict(status='deadline')
    save()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('start','status','stop','worker'))
    ap.add_argument('--project-dir',required=True)
    ap.add_argument('--server',default=os.environ.get('CCF_AR_CONTROL_SERVER','').strip() or None)
    ap.add_argument('--session')
    ap.add_argument('--until',type=int,help='campaign cutoff as Unix seconds')
    ap.add_argument('--thread',default=os.environ.get('CODEX_THREAD_ID'))
    ap.add_argument('--ack',help='exact event ID already relayed in the launching chat')
    a=ap.parse_args()
    if sys.platform!='darwin':ap.error('Only run from macOS')
    os.umask(0o077)
    label,folder=paths(a.server,a.project_dir)
    domain='gui/'+str(os.getuid())
    service=domain+'/'+label
    if a.mode=='worker':return watch(folder)
    def run(*args):
        return subprocess.run(['/bin/launchctl',*args],capture_output=True,text=True,timeout=15)
    info=run('print',service)
    if a.mode=='status':
        print(json.dumps(dict(loaded=not info.returncode,running='state = running' in info.stdout,
            record=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else None)))
        return
    if a.mode=='start':
        if not a.session or not a.thread or not a.until or a.until<=time.time():ap.error('need session, thread and future cutoff')
        if not re.fullmatch(r'[a-zA-Z0-9_-]+',a.session):ap.error('use a simple tmux name')
        cfg=dict(server=a.server,project=a.project_dir,session=a.session,thread=str(uuid.UUID(a.thread)),
                 until=a.until,ack=a.ack)
        snap=probe(cfg)
        if snap['status']=='unavailable' or snap['status'] in END:
            raise SystemExit('No live monitoring target: '+snap['status'])
    if info.returncode==0:
        result=run('bootout',service)
        if result.returncode:raise SystemExit(result.stderr)
    if a.mode=='stop':return
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    write(folder/'config.json',cfg)
    plist=folder/'launch.plist'
    args=[sys.executable,'-B',str(Path(__file__).resolve()),'worker','--project-dir',a.project_dir]
    if a.server:
        args.extend(['--server',a.server])
    spec={'Label':label,'ProgramArguments':args,'RunAtLoad':True,'ProcessType':'Background',
          'EnvironmentVariables':{'PATH':'/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin'},
          'StandardErrorPath':str(folder/'stderr.log')}
    plist.write_bytes(plistlib.dumps(spec))
    result=run('bootstrap',domain,str(plist))
    if result.returncode:raise SystemExit(result.stderr)
    print(json.dumps(dict(label=label,initial=snap['status'],until=a.until)))

if __name__=='__main__':main()

