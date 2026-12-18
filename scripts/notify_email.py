#!/usr/bin/env python3
"""Zero-dependency SMTP self-notification helper for ccf-autoresearch (QQ Mail / generic SMTP).

Credentials are read strictly from environment variables or a user-private env file
(default: ~/.config/ccf-autoresearch/email.env, chmod 600) outside the skill/git repo.
Never raises unhandled exceptions into the research daemon and never prints secrets.
"""

import argparse
from email.message import EmailMessage
import hashlib
import json
import os
import smtplib
import socket
import ssl
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_ENV_FILE = os.path.expanduser("~/.config/ccf-autoresearch/email.env")
DEFAULT_SMTP_HOST = "smtp.qq.com"
DEFAULT_SMTP_PORT = 465
DEFAULT_EVENTS = ("needs_confirmation", "unexpected_stop", "finished", "deadline")
VALID_EVENTS = frozenset(DEFAULT_EVENTS)

CATEGORY_LABELS = {
    "needs_confirmation": "需人工处理",
    "unexpected_stop": "异常中断",
    "deadline": "已达时间预算",
    "finished": "已完成",
    "test": "测试提醒",
}


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def parse_env_file(path: str) -> Dict[str, str]:
    """Parse a simple KEY=VALUE env file (ignoring comments and blank lines)."""
    out = {}  # type: Dict[str, str]
    if not path or not os.path.isfile(path):
        return out
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                if key:
                    out[key] = _strip_quotes(val)
    except OSError:
        return {}
    return out


def parse_events_csv(raw: str) -> Set[str]:
    if not raw:
        return set(DEFAULT_EVENTS)
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    selected = {p for p in parts if p in VALID_EVENTS}
    return selected if selected else set(DEFAULT_EVENTS)


def load_email_config(
    env_file: Optional[str] = None,
    events_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Load SMTP settings from process env first, falling back to private env_file."""
    resolved_file = os.path.expanduser(
        env_file or os.environ.get("CCF_AR_EMAIL_ENV") or DEFAULT_ENV_FILE
    )
    file_vals = parse_env_file(resolved_file)

    def get_val(name: str, default: str = "") -> str:
        env_v = os.environ.get(name)
        if env_v is not None and env_v.strip() != "":
            return env_v.strip()
        return file_vals.get(name, default).strip()

    disabled_raw = get_val("CCF_AR_NOTIFY_DISABLED", "").lower()
    disabled = disabled_raw in ("1", "true", "yes", "on")

    host = get_val("CCF_AR_SMTP_HOST", DEFAULT_SMTP_HOST) or DEFAULT_SMTP_HOST
    port_raw = get_val("CCF_AR_SMTP_PORT", str(DEFAULT_SMTP_PORT))
    try:
        port = int(port_raw)
    except ValueError:
        port = DEFAULT_SMTP_PORT

    user = get_val("CCF_AR_SMTP_USER", "")
    password = get_val("CCF_AR_SMTP_PASS", "")
    to_raw = get_val("CCF_AR_NOTIFY_TO", user) or user
    recipients = [r.strip() for r in to_raw.split(",") if r.strip()]

    events_raw = events_override if events_override else get_val("CCF_AR_NOTIFY_EVENTS", "")
    events = parse_events_csv(events_raw)

    configured = bool(not disabled and host and port > 0 and user and password and recipients)
    return {
        "configured": configured,
        "disabled": disabled,
        "env_file": resolved_file,
        "env_file_exists": os.path.isfile(resolved_file),
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "recipients": recipients,
        "events": sorted(events),
    }


def sanitize_error(exc: Exception, secret: str = "") -> str:
    msg = "{}: {}".format(type(exc).__name__, str(exc))
    if secret:
        msg = msg.replace(secret, "***")
    return msg[:300]


def _load_dedup(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {"sent": []}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("sent"), list):
            return data
    except (OSError, ValueError):
        pass
    return {"sent": []}


def _save_dedup(path: str, data: Dict[str, Any]) -> None:
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = "{}.tmp.{}".format(path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def compute_event_id(
    category: str,
    project_dir: str,
    wave: Any,
    phase: str,
    reason: str,
    session_tag: str = "",
) -> str:
    payload = [
        str(category),
        str(project_dir).rstrip("/"),
        str(wave),
        str(phase),
        str(reason).strip()[:300],
        str(session_tag),
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def format_notification(
    category: str,
    project_title: str,
    project_dir: str,
    reason: str,
    wave: Any = None,
    waves_executed: Optional[int] = None,
    phase: str = "",
    active_runs: Optional[List[str]] = None,
    summary_lines: Optional[List[str]] = None,
    next_step: str = "",
    event_id: str = "",
) -> Tuple[str, str]:
    label = CATEGORY_LABELS.get(category, category)
    short_title = (project_title or os.path.basename(project_dir.rstrip("/")) or "Research").strip()
    short_reason = " ".join((reason or "").split())[:60]

    if category in ("finished", "deadline") and waves_executed is not None:
        subject = "[CCF科研-{}] {} | 已跑 {} 波次".format(label, short_title, waves_executed)
    elif wave is not None:
        subject = "[CCF科研-{}] {} | Wave {} - {}".format(
            label, short_title, wave, short_reason or label
        )
    else:
        subject = "[CCF科研-{}] {} | {}".format(label, short_title, short_reason or label)

    now_str = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    host_name = socket.gethostname()
    lines = [
        "【事件类型】{} ({})".format(label, category),
        "【触发时间】{}".format(now_str),
        "【控制主机】{}".format(host_name),
        "【研究项目】{}".format(short_title),
        "【NAS 路径】{}".format(project_dir or "-"),
    ]
    if wave is not None or phase:
        lines.append("【当前状态】Wave={} | Phase={}".format(wave if wave is not None else "-", phase or "-"))
    if waves_executed is not None:
        lines.append("【本次波次】{}".format(waves_executed))
    if active_runs:
        lines.append("【活跃任务】{}".format(", ".join(str(r) for r in active_runs[:6])))
    if reason:
        lines.extend(["", "【触发原因 / 摘要】", reason.strip()[:1200]])
    if summary_lines:
        cleaned = [str(x).rstrip() for x in summary_lines if str(x).strip()]
        if cleaned:
            lines.extend(["", "【关键进展摘要】"] + cleaned[:20])
    if next_step:
        lines.extend(["", "【建议下一步】", next_step.strip()[:600]])
    if event_id:
        lines.extend(["", "Event ID: {}".format(event_id)])
    lines.extend([
        "",
        "---",
        "此邮件由 ccf-autoresearch 零 Token 自动发出，仅作状态提醒，不会自动审批、修改代码或重启实验。",
    ])
    return subject, "\n".join(lines) + "\n"


def _deliver_once(
    host: str,
    port: int,
    user: str,
    password: str,
    recipients: List[str],
    msg: EmailMessage,
    timeout: int,
) -> None:
    """Deliver a single EmailMessage once over SMTP_SSL (465) or STARTTLS (587/other)."""
    context = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=timeout, context=context) as server:
            server.login(user, password)
            server.send_message(msg, from_addr=user, to_addrs=recipients)
    else:
        with smtplib.SMTP(host, port, timeout=timeout) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(user, password)
            server.send_message(msg, from_addr=user, to_addrs=recipients)


def send_smtp_email(
    cfg: Dict[str, Any],
    subject: str,
    body: str,
    timeout: int = 20,
    retries: int = 3,
    retry_delays: Tuple[int, ...] = (3, 10),
) -> Dict[str, Any]:
    """Send a UTF-8 email with automatic retries, backoff, and 465 -> 587 STARTTLS fallback."""
    if not cfg.get("configured"):
        reason = "disabled" if cfg.get("disabled") else "not_configured"
        return {"ok": False, "skipped": reason}

    user = cfg["user"]
    password = cfg["password"]
    recipients = cfg["recipients"]
    host = cfg["host"]
    port = int(cfg["port"])
    max_attempts = max(1, int(retries))

    msg = EmailMessage()
    # Keep From identical to SMTP auth user (required by QQ Mail SMTP: 501 guard).
    msg["From"] = user
    msg["To"] = ", ".join(recipients)
    msg["Subject"] = subject
    msg.set_content(body, subtype="plain", charset="utf-8")

    last_err = ""
    attempts_used = 0
    for idx in range(max_attempts):
        attempts_used = idx + 1
        # On the final attempt, if configured on 465 SSL, automatically fall back to 587 STARTTLS.
        use_port = 587 if (port == 465 and max_attempts > 1 and idx == max_attempts - 1) else port
        try:
            _deliver_once(host, use_port, user, password, recipients, msg, timeout)
            return {
                "ok": True,
                "host": host,
                "port": use_port,
                "attempts": attempts_used,
                "recipient_count": len(recipients),
            }
        except smtplib.SMTPAuthenticationError as exc:
            return {
                "ok": False,
                "error": sanitize_error(exc, secret=password),
                "attempts": attempts_used,
            }
        except Exception as exc:
            last_err = sanitize_error(exc, secret=password)
            if idx < max_attempts - 1:
                delay = (
                    retry_delays[idx]
                    if idx < len(retry_delays)
                    else (retry_delays[-1] if retry_delays else 0)
                )
                if delay > 0:
                    time.sleep(delay)

    return {"ok": False, "error": last_err, "attempts": attempts_used}


def send_alert(
    category: str,
    project_title: str,
    project_dir: str,
    reason: str,
    wave: Any = None,
    waves_executed: Optional[int] = None,
    phase: str = "",
    active_runs: Optional[List[str]] = None,
    summary_lines: Optional[List[str]] = None,
    next_step: str = "",
    env_file: Optional[str] = None,
    events_override: Optional[str] = None,
    dedup_file: Optional[str] = None,
    event_id: Optional[str] = None,
    session_tag: str = "",
    timeout: int = 20,
    retries: int = 3,
    retry_delays: Tuple[int, ...] = (3, 10),
) -> Dict[str, Any]:
    """Filter by configured event categories, deduplicate by event_id, and send SMTP email."""
    cfg = load_email_config(env_file=env_file, events_override=events_override)
    if not cfg["configured"]:
        return {"ok": False, "skipped": "disabled" if cfg["disabled"] else "not_configured"}

    if category != "test" and category not in cfg["events"]:
        return {"ok": False, "skipped": "category_filtered", "category": category}

    eid = event_id or compute_event_id(
        category, project_dir, wave, phase, reason, session_tag=session_tag
    )
    dedup_data = _load_dedup(dedup_file) if dedup_file else None
    if dedup_data is not None and eid in dedup_data.get("sent", []):
        return {"ok": True, "skipped": "duplicate", "event_id": eid}

    subject, body = format_notification(
        category=category,
        project_title=project_title,
        project_dir=project_dir,
        reason=reason,
        wave=wave,
        waves_executed=waves_executed,
        phase=phase,
        active_runs=active_runs,
        summary_lines=summary_lines,
        next_step=next_step,
        event_id=eid,
    )
    res = send_smtp_email(
        cfg,
        subject,
        body,
        timeout=timeout,
        retries=retries,
        retry_delays=retry_delays,
    )
    res["event_id"] = eid
    res["category"] = category
    if res.get("ok") and dedup_data is not None and dedup_file:
        sent_list = list(dedup_data.get("sent", []))
        sent_list.append(eid)
        dedup_data["sent"] = sent_list[-200:]
        dedup_data["last_sent_at"] = int(time.time())
        dedup_data["last_category"] = category
        dedup_data["last_event_id"] = eid
        try:
            _save_dedup(dedup_file, dedup_data)
        except OSError:
            pass
    return res


def watch_local_project(args: argparse.Namespace) -> int:
    """Optional zero-token backup watcher on the controller host (catches SIGKILL / unexpected tmux death)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import check_attention  # type: ignore

    dedup_file = args.dedup_file or os.path.join(
        args.project_dir, ".autoresearch", "runtime", "email_alerts.json"
    )
    spec_path = os.path.join(args.project_dir, ".autoresearch", "spec.json")
    title = ""
    if os.path.isfile(spec_path):
        try:
            with open(spec_path, "r", encoding="utf-8") as fh:
                title = str(json.load(fh).get("title") or "")
        except (OSError, ValueError):
            pass

    poll_s = max(15, int(args.poll_interval))
    terminal_sent = False
    while True:
        if args.until and time.time() >= float(args.until):
            return 0
        try:
            snap = check_attention.classify(
                check_attention.snapshot(args.project_dir, args.session)
            )
        except Exception:
            time.sleep(poll_s)
            continue

        status = str(snap.get("status") or "")
        eid = str(snap.get("event_id") or "")
        if status in VALID_EVENTS and eid:
            # Skip if research_daemon already sent a direct email in the last 180s for the same category.
            dedup = _load_dedup(dedup_file)
            recently_notified = (
                dedup.get("last_category") == status
                and (time.time() - float(dedup.get("last_sent_at") or 0)) < 180
            )
            if not recently_notified:
                reason = (
                    "控制端 tmux 会话 '{}' 已退出或触发状态 '{}'".format(args.session, status)
                    if status == "unexpected_stop"
                    else "守护进程状态变更为 '{}'，请检查日志与最新进展".format(status)
                )
                send_alert(
                    category=status,
                    project_title=title,
                    project_dir=args.project_dir,
                    reason=reason,
                    wave=snap.get("wave"),
                    phase=str(snap.get("phase") or ""),
                    active_runs=snap.get("active") or [],
                    next_step="请查看 {}/daemon.log 及 .autoresearch/reviews/ 最新记录。".format(
                        args.project_dir
                    ),
                    env_file=args.env_file,
                    events_override=args.events,
                    dedup_file=dedup_file,
                    event_id="watch-" + eid,
                )
            if status in ("finished", "deadline", "unexpected_stop"):
                terminal_sent = True
                return 0
        if terminal_sent:
            return 0
        time.sleep(poll_s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-file", default=None, help="Private SMTP env file (default: ~/.config/ccf-autoresearch/email.env)")
    ap.add_argument("--events", default=None, help="Comma-separated event categories to send")
    ap.add_argument("--test", action="store_true", help="Send one test self-notification email and exit")
    ap.add_argument("--check", action="store_true", help="Check config status without printing secrets")
    ap.add_argument("--watch", action="store_true", help="Run optional 0-token local backup watcher for a tmux session")
    ap.add_argument("--project-dir", default="", help="Absolute project directory on NAS")
    ap.add_argument("--session", default="", help="Controller tmux session name (for --watch)")
    ap.add_argument("--until", type=int, default=0, help="Unix cutoff timestamp (for --watch)")
    ap.add_argument("--poll-interval", type=int, default=90, help="Poll seconds (for --watch)")
    ap.add_argument("--dedup-file", default=None, help="JSON path for event_id deduplication")
    ap.add_argument("--category", default="needs_confirmation", help="Category for manual one-shot send")
    ap.add_argument("--title", default="", help="Project title for manual send")
    ap.add_argument("--reason", default="", help="Reason/summary for manual send")
    args = ap.parse_args()

    if args.check:
        cfg = load_email_config(env_file=args.env_file, events_override=args.events)
        safe = {
            "configured": cfg["configured"],
            "disabled": cfg["disabled"],
            "env_file": cfg["env_file"],
            "env_file_exists": cfg["env_file_exists"],
            "host": cfg["host"],
            "port": cfg["port"],
            "user_set": bool(cfg["user"]),
            "password_len": len(cfg["password"]),
            "recipient_count": len(cfg["recipients"]),
            "events": cfg["events"],
        }
        print(json.dumps(safe, ensure_ascii=False, indent=2))
        return 0 if cfg["configured"] else 1

    if args.test:
        res = send_alert(
            category="test",
            project_title="CCF-Autoresearch 邮件提醒测试",
            project_dir=args.project_dir or os.getcwd(),
            reason="这是一封来自 ccf-autoresearch 的 QQ 邮箱自提醒测试邮件。收到此邮件即表示 SMTP 配置与网络直连全部正常！",
            next_step="如果本邮件落入垃圾箱，请点一次“这不是垃圾邮件”并将自己的 QQ 邮箱加入白名单；建议在微信开启“QQ邮箱提醒”以获得手机实时推送。",
            env_file=args.env_file,
            events_override=args.events,
            event_id="test-{}".format(int(time.time())),
        )
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.watch:
        if not args.project_dir or not args.session:
            ap.error("--watch requires --project-dir and --session")
        return watch_local_project(args)

    if args.reason:
        res = send_alert(
            category=args.category,
            project_title=args.title,
            project_dir=args.project_dir,
            reason=args.reason,
            env_file=args.env_file,
            events_override=args.events,
            dedup_file=args.dedup_file,
        )
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
