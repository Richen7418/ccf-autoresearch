#!/usr/bin/env python3
"""One read-only check for the desktop heartbeat. No scheduler, edits or job control."""
import argparse
import inspect
import json
import os
import shlex
import sys


def snapshot(project, session):
    import json, re, subprocess, time
    from pathlib import Path
    root = Path(project)
    state = json.loads((root/'.autoresearch/runtime/state.json').read_text())
    log = root/'daemon.log'
    with log.open('rb') as f:
        f.seek(max(0, f.seek(0, 2)-65536))
        data = f.read().decode('utf-8', 'replace')
    entries = re.findall(r'(?m)^\[([0-9 :\-]+)\]\[ccf-autoresearch-daemon\] (.*)$', data)
    start = max((i for i, (_, line) in enumerate(entries) if line.startswith('Started daemon |')), default=0)
    proc = subprocess.run(['tmux','list-panes','-t','='+session+':','-F','#{pane_dead}'],
                          capture_output=True, text=True, timeout=8)
    if proc.returncode and not any(x in proc.stderr.lower() for x in
                                   ('no server running','no such file','can\'t find','no sessions')):
        raise RuntimeError('could not verify tmux')
    end = root/'deadline_epoch'
    return dict(live='0' in proc.stdout.splitlines(), entries=entries[start:],
                wave=state.get('wave'), phase=state.get('phase',''),
                active=state.get('active_run_ids',[]),
                expired=end.is_file() and time.time() >= int(end.read_text().strip()))


def classify(s):
    import hashlib
    lines = s['entries']
    stamp, last = lines[-1] if lines else ('', '')
    phase = str(s['phase'])
    review = ('Paused for user review', 'Paused by campaign safeguard', 'Repair stopped',
              'GUARD BLOCKED', 'Missing new Critic verdict', 'Runtime changed during planning',
              '=== DISCOVERY ALERT', 'DISCOVERY ALERT', 'BLOCKED:', 'Runtime phase is BLOCKED')
    # Older daemons printed a clean exit even when a Builder submitted nothing.
    # Inspect only the latest launch. Never re-alert an earlier launch or a dry run.
    legacy_empty = (not s['live'] and not s['active'] and phase == 'BUILDING'
                    and last.startswith('Daemon finished cleanly')
                    and any(msg.startswith('Builder finished Wave ') and
                            'without registering active_run_ids' in msg for _, msg in lines[-2:]))
    if legacy_empty and not s['expired']:
        status = 'needs_confirmation'
    elif phase.startswith(('BLOCKED','REFRAME_ALERT')) or last.startswith(review):
        status = 'needs_confirmation'
    elif s['expired'] or last.startswith(('Reached --max-hours', 'Time budget reached')):
        status = 'deadline'
    elif s['live']:
        status = 'running'
    elif last.startswith('Daemon finished cleanly') and phase == 'BUILDING':
        status = 'unexpected_stop'
    elif last.startswith(('Daemon finished cleanly', 'Run manually killed')) and not s['active']:
        status = 'finished'
    else:
        status = 'unexpected_stop'
    # Log text may be untrusted. Only report sanitized event keys, never raw tracebacks.
    key = [lines[0] if lines else None, stamp, last, phase, s['active'], status]
    out = {k:s[k] for k in ('wave','phase','active','live','expired')}
    out.update(status=status, last_log_time=stamp,
               event_id=None if status=='running' else hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20])
    return out


def main():
    from nas_bridge import NASBridge
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-dir',required=True)
    ap.add_argument('--session',required=True)
    ap.add_argument('--server',default=os.environ.get('CCF_AR_CONTROL_SERVER','').strip() or None)
    ap.add_argument('--config')
    ap.add_argument('--local',action='store_true',help='On the controller itself')
    args=ap.parse_args()
    b=NASBridge(args.project_dir,server=args.server,config_path=args.config,force_local=args.local)
    # Only a small, classified snapshot crosses SSH. No files are installed on the controller.
    script = ('import json,sys\n'+inspect.getsource(snapshot)+'\n'+inspect.getsource(classify)+
              '\nprint(json.dumps(classify(snapshot(*sys.argv[1:]))))\n')
    try:
        command='python3 -B - {} {}'.format(shlex.quote(args.project_dir),shlex.quote(args.session))
        result=b.run_shell(command,input_text=script,timeout=25)
        if result.returncode:
            raise RuntimeError('controller check failed')
        status=json.loads(result.stdout.strip().splitlines()[-1])
    except Exception as exc:
        print(json.dumps({'status':'unavailable','type':type(exc).__name__}))
        return 2
    print(json.dumps(status,ensure_ascii=False))
    return 0


if __name__=='__main__':
    sys.exit(main())
