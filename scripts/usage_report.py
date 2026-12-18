"""Offline wave accounting on a Linux NAS controller. No model or GPU calls."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from role_context import SESSION, read_usage, session_file

TOTALS = ("input_tokens", "cached_input_tokens", "uncached_input", "output_tokens",
          "reasoning_output_tokens", "total_tokens", "calls")


def summary(rows):
    totals = {k:sum(v[k] for v in rows if v.get("available")) for k in TOTALS}
    totals["hit_rate"] = (totals["cached_input_tokens"]/totals["input_tokens"]
                          if totals["input_tokens"] else None)
    totals["recorded"] = sum(bool(v.get("available")) for v in rows)
    totals["missing"] = len(rows)-totals["recorded"]
    totals["resumes"] = sum(bool(v.get("resumed")) for v in rows)
    return totals


def report(folder):
    waves = {}
    for path in sorted(folder.glob("[0-9]*")):
        if not path.is_dir() or not path.name.isdigit():
            continue
        rows = [json.loads(f.read_text()) for f in sorted(path.glob("*.json"))]
        waves[path.name] = summary(rows)
        waves[path.name]["roles"] = {r:summary([v for v in rows if v["role"]==r])
                                     for r in sorted({v["role"] for v in rows})}
    return waves


def backfill(root, repo, first, last, destination=None):
    """Only unambiguous successful project turns. Preserve existing receipts."""
    sessions = collections.defaultdict(list)
    home = os.environ.get("CODEX_HOME") or str(Path.home()/".codex")
    for f in sorted((root/"runtime/logs").glob("wave-*.log")):
        w=int(f.name.split("-")[1])
        if not first <= w <= last:
            continue
        with f.open() as stream:
            header=stream.read(4096)
        match=SESSION.search(header)
        fields=re.search(r"role=(\S+) stage=(\S+) effort=(\S+)",header)
        if not match or not fields or "Exit Code: 0 " not in header:
            raise ValueError("incomplete turn log "+f.name)
        sessions[match[1]].append((w,*fields.groups()))
    if not sessions:
        raise ValueError("no matching turn logs")
    pending = []
    for sid,desc in sessions.items():
        path=session_file(sid,repo,home)
        if not path:
            raise ValueError("project-scoped session unavailable at wave "+str(desc[0][0]))
        turns=read_usage(path)
        if len(turns)!=len(desc) or any(not x["completed"] for x in turns):
            raise ValueError("ambiguous CLI session, include every wave of the same session")
        for i,(data,(w,role,stage,effort)) in enumerate(zip(turns,desc)):
            uid=hashlib.sha256(data.pop("turn").encode()).hexdigest()
            target=(destination or root)/"planning/usage"/format(w,"03")/(uid+".json")
            rec=dict(data,available=True,role=role,stage=stage,wave=w,effort=effort,rc=0,resumed=i>0)
            if target.exists():
                if json.loads(target.read_text())!=rec:
                    raise ValueError("conflicting prior receipt")
            else:
                pending.append((target,rec))
    for path,rec in pending:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x") as h:
            json.dump(rec,h,sort_keys=True)
    return len(pending)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-dir",required=True,type=Path)
    p.add_argument("--backfill",nargs=2,type=int,metavar=("FIRST","LAST"))
    args=p.parse_args()
    if not sys.platform.startswith("linux"):
        p.error("Run on the NAS controller")
    root=args.project_dir.resolve()/".autoresearch"
    spec=json.loads((root/"spec.json").read_text())
    if Path(spec["project_dir"]).resolve()!=root.parent:
        p.error("project mismatch")
    if args.backfill:
        backfill(root,spec["repo_dir"],*args.backfill)
    print(json.dumps(report(root/"planning/usage"),indent=2))
