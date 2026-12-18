"""Per-controller context leases. NAS evidence remains authoritative after rotation."""
import hashlib
import json
import os
from pathlib import Path
import re
import time

SESSION = re.compile(r"(?im)^session id: ([0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})\s*$")
MAX_TURNS = 3
MAX_AGE = 20 * 60


def session_file(sid, repo, home):
    """Match only a CLI-created exec session under the current account and exact repo."""
    if not SESSION.fullmatch("session id: " + sid):
        return
    root = Path(home) / "sessions"
    for day in {time.strftime("%Y/%m/%d", clock(time.time() - offset))
                for clock in (time.gmtime, time.localtime) for offset in (0, 86400)}:
        for path in (root / day).glob("rollout-*-" + sid + ".jsonl"):
            if path.is_symlink():
                continue
            with path.open("rb") as f:
                head = json.loads(f.readline(262144))
            meta = head.get("payload") or {}
            if (head.get("type") == "session_meta" and meta.get("source") == "exec"
                    and meta.get("id") == sid and meta.get("cwd")
                    and os.path.realpath(meta["cwd"]) == os.path.realpath(repo)):
                return path


def has_room(path, count=1):
    # Use the latest context size, never cumulative token usage. Missing data rotates.
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 1024 * 1024))
        for line in reversed(f.read().splitlines()):
            if b'"token_count"' not in line[:180]:
                continue
            data = json.loads(line).get("payload") or {}
            info = data.get("info") or {}
            last = info.get("last_token_usage") or {}
            if info.get("model_context_window") and last.get("input_tokens"):
                size = last["input_tokens"] + last.get("output_tokens",0)
                usage = read_usage(path)
                rate = usage[-1]["hit_rate"] if usage else None
                if rate is not None and (rate < .65 or not usage[-1]["completed"]):
                    return False
                # Admit one more short turn on very high cache hits. Require more space
                # when recent cache reuse was weak, even below the absolute size cap.
                ratio = .35 if rate is not None and rate < .90 else .50
                if count >= MAX_TURNS and (rate is None or rate < .96 or size > 90000):
                    return False
                return size < min(130000, info["model_context_window"] * ratio)
    return False


class RoleContexts:
    """No global latest-session lookup or persistent resume pointer."""
    def __init__(self, home=None):
        self.home = home or os.environ.get("CODEX_HOME") or str(Path.home() / ".codex")
        self.slots = {}

    def start(self, role, wave, repo, model, effort, prefix, contract):
        key = (os.path.realpath(repo), model, effort, contract, hashlib.sha256(prefix.encode()).hexdigest())
        old = self.slots.pop(role, None)
        if role not in ("builder", "strategy") or not old:
            return None, 1, key
        stamp, previous, prior_key, count, sid, version = old
        if (key != prior_key or not 0 < wave - previous <= 3 or count >= MAX_TURNS + 1
                or not 0 <= time.monotonic() - stamp < MAX_AGE):
            return None, 1, key
        try:
            path = session_file(sid, repo, self.home)
            if path and path.stat().st_mtime_ns == version and has_room(path, count):
                return sid, count + 1, key
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            pass
        return None, 1, key

    def save(self, role, wave, lease, stderr):
        resumed, count, key = lease
        if role not in ("builder", "strategy"):
            return
        match = SESSION.search(stderr[:4096])
        sid = match.group(1) if match else resumed
        if not sid or (resumed and sid != resumed):
            return
        try:
            path = session_file(sid, key[0], self.home)
            if path:
                self.slots[role] = (time.monotonic(), wave, key, count, sid, path.stat().st_mtime_ns)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            pass


def read_usage(path):
    """Only project-scoped metadata. Count each server response once across CLI resumes."""
    keys = ("input_tokens","cached_input_tokens","output_tokens","reasoning_output_tokens","total_tokens")
    turns = []
    previous = None
    active = None
    with path.open("rb") as stream:
        for raw in stream:
            if b'"event_msg"' not in raw[:160] or not any(
                    x in raw[:220] for x in (b'"task_started"',b'"task_complete"',b'"token_count"',b'"turn_aborted"')):
                continue
            event = json.loads(raw)["payload"]
            if event["type"]=="task_started":
                active = dict(turn=event["turn_id"], calls=0, **dict.fromkeys(keys,0))
                continue
            if active is None:
                continue
            if event["type"] in ("task_complete","turn_aborted"):
                if active["calls"]:
                    active["completed"] = event["type"]=="task_complete"
                    active["uncached_input"] = active["input_tokens"]-active["cached_input_tokens"]
                    active["hit_rate"] = active["cached_input_tokens"]/max(1,active["input_tokens"])
                    turns.append(active)
                active = None
                continue
            info = event.get("info") or {}
            total = info.get("total_token_usage")
            last = info.get("last_token_usage")
            if not total or not last or total == previous:
                continue
            if previous and any(total[k]-previous[k]!=last[k] for k in keys):
                raise ValueError("usage discontinuity")
            if not 0 <= last["cached_input_tokens"] <= last["input_tokens"]:
                raise ValueError("invalid cache counters")
            previous = total
            active["calls"] += 1
            for k in keys:
                active[k] += last[k]
    return turns


def record_usage(bridge, root, repo, stderr, wave, role, stage, effort, rc, local):
    """Do not bill cached input twice. Unavailable telemetry remains explicitly unknown."""
    import hashlib
    import uuid
    record = dict(wave=wave,role=role,stage=stage,effort=effort,rc=rc,available=False)
    match = SESSION.search(stderr[:4096])
    if local and match:
        home = os.environ.get("CODEX_HOME") or str(Path.home()/".codex")
        path = session_file(match.group(1),repo,home)
        if path:
            data = read_usage(path)
            if data and rc==0 and data[-1]["completed"]:
                record.update(data[-1],available=True,resumed=len(data)>1)
    uid = hashlib.sha256(record.pop("turn").encode()).hexdigest() if record.get("turn") else uuid.uuid4().hex
    folder = root+"/planning/usage/{:03d}".format(wave)
    bridge.mkdir_p(folder)
    bridge.write_json_atomic(folder+"/"+uid+".json",record)
    return record
